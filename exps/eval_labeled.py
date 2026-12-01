"""Compare models on the **labeled** split, in one table per question.

The labeled counterpart of `exps/eval_unlabeled.py`. Everything here needs
ground truth; everything there needs none. Together they are the whole picture,
and both print markdown ready to paste into docs/status.md.

Three questions, three tables:

1. **How accurate?** accuracy, average precision and loss on train and valid,
   plus valid F1 plain and class-balanced. AP and loss match `app_loss_acc.txt`.
   The plain and balanced numbers can disagree in sign on a rare class -- with 16
   Manouvre and 4 ExFlap segments in the valid split, one segment moves an F1 by
   0.06 -- so both are always shown.
2. **Which classes pay?** per-class valid F1 side by side, flagging any class
   that moves by `flag_delta` between models.
3. **Does it survive a different tag?** the same valid segments with the
   accelerometer frame perturbed. The labeled split is one logger type mounted
   much the same way on every bird, so plain accuracy cannot see this at all.

Reuses `behavior.utils.per_class_statistics{,_balanced}`, the same functions
`scripts/batch_train_supervised.py` writes its CSVs with, so every number matches
`failed/<exp>_<stem>/per_class_metrics_*.csv` and `app_loss_acc.txt` exactly. It
recomputes from the checkpoints rather than reading those files, so it works for
any model and any perturbation. It replaces the former
`compare_per_class_metrics.py` and `eval_rotation_robustness.py`.

Two runs compare only on segments both held out, at the same epoch. `split_file`
rebuilds the valid split a run borrowed from another data file, and
`checkpoints` picks a fixed-epoch checkpoint; both mirror
`scripts/batch_train_supervised.py`. Train accuracy stays each run's own and
does not compare.

  /home/fatemeh/miniconda3/envs/bird/bin/python exps/eval_labeled.py
"""

import math

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.metrics import average_precision_score

from behavior import data as bd
from behavior import model as bm
from behavior import utils as bu
from behavior.data_augmentation import random_rotation_matrix


def rot_x(deg, device):
    """Rotation about the x axis: a change in the tag's mounting pitch."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], device=device)


def swap_xy(device):
    """Swap x and y: the Ornitela vs UvA-BiTS column convention.

    A reflection (det -1), so outside SO(3) and outside what the rotation
    augmentation samples -- which makes it a genuine out-of-distribution test.
    """
    return torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], device=device
    )


def apply_rot(x, mat):
    """x: (N, C, T). Rotate the acc channels 0..2 only: v' = R @ v."""
    out = x.clone()
    out[:, :3, :] = torch.einsum("ij,njt->nit", mat, x[:, :3, :])
    return out


def burst_keys(cfg, data_file):
    """`bd.burst_keys` in this file's cfg-first calling convention."""
    return bd.burst_keys(data_file, cfg.labels_to_use, cfg.glen)


def valid_keys(cfg, data_file, device):
    """The segments another data file holds out, as keys of `burst_keys`."""
    keys = burst_keys(cfg, data_file)
    _, ldts = bd.load_csv_pandas(data_file, cfg.labels_to_use, glen=cfg.glen)
    ldts = torch.tensor(ldts, device=device)
    _, valid = bu.stratified_split(
        ldts[:, 0], split_ratios=[cfg.train_per, 1 - cfg.train_per], seed=cfg.seed
    )
    return {keys[i] for i in valid.cpu().numpy()}


def build_splits(cfg, device, in_channels=4):
    """The exact train/valid split of scripts/batch_train_supervised.py.

    The label tensor must be on `device` before `stratified_split`: it seeds a
    `torch.Generator(device=...)`, so a CPU tensor gives a different split and
    silently mixes training segments into the validation set.

    `in_channels=7` appends the magnitude channels of `bd.add_magnitude_features`,
    for a model trained with `add_magnitudes`. The split itself does not change.

    `cfg.split_file` mirrors the option of the same name in
    `scripts/batch_train_supervised.py`: a run trained with it borrowed another
    file's valid split, so this rebuilds that split instead of the stratified
    one.

    """
    # `.get`: callers that do not compare two data files, such as
    # `exps/plot_errors.py`, do not carry the key at all.
    split_file = cfg.get("split_file")
    bu.set_seed(cfg.seed)
    igs, ldts = bd.load_csv_pandas(cfg.data_file, cfg.labels_to_use, glen=cfg.glen)
    igs = torch.tensor(igs, device=device)
    ldts = torch.tensor(ldts, device=device)
    if split_file:
        keys = burst_keys(cfg, cfg.data_file)
        borrowed = valid_keys(cfg, split_file, device)
        is_valid = torch.tensor(
            [k in borrowed for k in keys], dtype=torch.bool, device=device
        )
        all_idx = torch.arange(len(keys), device=device)
        splits = (all_idx[~is_valid], all_idx[is_valid])
    else:
        splits = bu.stratified_split(
            ldts[:, 0], split_ratios=[cfg.train_per, 1 - cfg.train_per], seed=cfg.seed
        )
    out = {}
    for name, idx in zip(("train", "valid"), splits):
        dataset = bd.BirdDataset(
            igs[idx].cpu().numpy(),
            ldts[idx].cpu().numpy(),
            None,
            channel_first=True,
            add_magnitudes=in_channels == 7,
        )
        x = torch.stack([dataset[i][0] for i in range(len(dataset))]).to(device)
        y = torch.tensor(
            [int(dataset[i][1][0]) for i in range(len(dataset))], device=device
        )
        out[name] = (x, y)
    return out


def channels_of(cfg, exp):
    """Input channels the checkpoint was trained with (4, or 7 with magnitudes)."""
    return int(cfg.in_channels.get(str(exp), 4))


def checkpoint_of(cfg, exp):
    """Checkpoint file for a run.

    The best-validation one unless `checkpoints` names another. That argmax
    lands at a different epoch in every run, so to compare two runs as models
    rather than as checkpoint ages, point both at a fixed epoch instead --
    `<exp>_4000.pth`, written when training runs with `save_final`.
    """
    return cfg.get("checkpoints", {}).get(str(exp), f"{exp}_best.pth")


def load_model(cfg, exp, device):
    model = bm.BirdModelSmallDilated(
        channels_of(cfg, exp), 20, len(cfg.labels_to_use)
    ).to(device)
    bm.load_model(f"{cfg.save_path}/{checkpoint_of(cfg, exp)}", model, device)
    model.eval()
    return model


@torch.no_grad()
def predict(model, x):
    return model(x).argmax(1)


@torch.no_grad()
def scores(model, x, y):
    """Accuracy, average precision and cross-entropy loss for one split.

    AP and loss are computed exactly as `behavior.utils` does when training
    writes `app_loss_acc.txt`, so the values line up with that file.
    """
    logits = model(x)
    prob = torch.softmax(logits, dim=1).cpu().numpy()
    labels = y.cpu().numpy()
    loss = torch.nn.functional.cross_entropy(logits, y).item()
    accuracy = (logits.argmax(1) == y).float().mean().item() * 100
    ap = average_precision_score(labels, prob)
    return accuracy, ap, loss


def confusion(pred, y, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y.cpu().numpy(), pred.cpu().numpy()), 1)
    return cm  # rows = true, cols = predicted, as behavior.utils expects


def accuracy_table(cfg, splits_by_ch, models, names):
    rows = []
    for exp, model in models.items():
        splits = splits_by_ch[channels_of(cfg, exp)]
        row = {"model": f"exp{exp}"}
        for stage, (x, y) in splits.items():
            acc, ap, loss = scores(model, x, y)
            row[f"{stage}_acc"] = acc
            row[f"{stage}_AP"] = ap
            row[f"{stage}_loss"] = loss
        cm = confusion(
            predict(model, splits["valid"][0]), splits["valid"][1], len(names)
        )
        plain = bu.per_class_statistics(cm, names)
        balanced = bu.per_class_statistics_balanced(cm, names)
        row["valid_F1"] = plain.set_index("Class").loc["Combined", "F1 Score"]
        row["valid_F1_bal"] = balanced.set_index("Class").loc["Combined", "F1 Score"]
        rows.append(row)
    return pd.DataFrame(rows).round(2)


def per_class_table(cfg, splits_by_ch, models, names, kind):
    """kind: 'plain' or 'balanced'."""
    stats = {}
    for exp, model in models.items():
        splits = splits_by_ch[channels_of(cfg, exp)]
        cm = confusion(
            predict(model, splits["valid"][0]), splits["valid"][1], len(names)
        )
        fn = (
            bu.per_class_statistics
            if kind == "plain"
            else bu.per_class_statistics_balanced
        )
        stats[f"exp{exp}"] = fn(cm, names).set_index("Class")["F1 Score"]
    out = pd.DataFrame(stats)
    if len(models) == 2:
        a, b = out.columns
        out["delta"] = (out[b] - out[a]).round(2)
        out["moved"] = np.where(out["delta"].abs() >= cfg.flag_delta, "<<", "")
    return out


def robustness_table(cfg, splits_by_ch, models, device):
    """Rotate the acc channels only.

    `apply_rot` touches channels 0..2, which is the whole perturbation for a
    7-channel model too: mag, dyn_mag and jerk_mag are norms of acceleration and
    so are unchanged by any rotation shared across the segment. Recomputing them
    from the rotated acc would give the same numbers back.
    """
    perturbations = [("clean", None), ("xy_swap", swap_xy(device))]
    perturbations += [(f"pitch_{d}", rot_x(d, device)) for d in cfg.pitches]

    rows = []
    for name, mat in perturbations:
        row = {"valid under": name}
        for exp, model in models.items():
            x, y = splits_by_ch[channels_of(cfg, exp)]["valid"]
            xx = x if mat is None else apply_rot(x, mat)
            row[f"exp{exp}"] = (predict(model, xx) == y).float().mean().item() * 100
        rows.append(row)

    torch.manual_seed(0)
    dtype = next(iter(splits_by_ch.values()))["valid"][0].dtype
    mats = [
        random_rotation_matrix(device=device, dtype=dtype) for _ in range(cfg.n_so3)
    ]
    row = {"valid under": f"so3 (mean of {cfg.n_so3})"}
    for exp, model in models.items():
        x, y = splits_by_ch[channels_of(cfg, exp)]["valid"]
        accs = [
            (predict(model, apply_rot(x, m)) == y).float().mean().item() * 100
            for m in mats
        ]
        row[f"exp{exp}"] = float(np.mean(accs))
    rows.append(row)
    return pd.DataFrame(rows).round(2)


def as_markdown(df, index=False):
    """Markdown table, without pulling in `tabulate` for four lines of work."""
    df = df.reset_index() if index else df
    cells = [
        [f"{v:.2f}" if isinstance(v, float) else str(v) for v in row]
        for row in df.itertuples(index=False)
    ]
    header = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in cells]
    return "\n".join(lines)


def main(cfg):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # One split per input width in use; the segments and their order are the same,
    # only the channel count differs.
    splits_by_ch = {
        c: build_splits(cfg, device, c)
        for c in sorted({channels_of(cfg, exp) for exp in cfg.model_exps})
    }
    splits = next(iter(splits_by_ch.values()))
    names = [bu.ind2name[i] for i in cfg.labels_to_use]
    models = {exp: load_model(cfg, exp, device) for exp in cfg.model_exps}
    n_train, n_valid = len(splits["train"][1]), len(splits["valid"][1])
    print(
        f"{cfg.data_file}\n{n_train} train / {n_valid} valid segments, "
        f"{len(names)} classes, seed {cfg.seed}\n"
        f"input channels: "
        + ", ".join(f"exp{e} {channels_of(cfg, e)}" for e in cfg.model_exps)
        + "\n"
    )
    print("## Accuracy\n")
    print(as_markdown(accuracy_table(cfg, splits_by_ch, models, names)))

    print("\n## Per-class valid F1\n")
    print(
        as_markdown(
            per_class_table(cfg, splits_by_ch, models, names, "plain"), index=True
        )
    )
    print("\n## Per-class valid F1, class-balanced\n")
    print(
        as_markdown(
            per_class_table(cfg, splits_by_ch, models, names, "balanced"), index=True
        )
    )

    print("\n## Orientation robustness (valid split, accelerometer frame perturbed)\n")
    print(as_markdown(robustness_table(cfg, splits_by_ch, models, device)))

    # valid segments per class, so a per-class swing can be read for what it is
    counts = pd.Series(splits["valid"][1].cpu().numpy()).value_counts().sort_index()
    print(
        "\nvalid segments per class: "
        + ", ".join(f"{names[i]} {c}" for i, c in counts.items())
    )


if __name__ == "__main__":
    config = {
        "data_file": "/home/fatemeh/Downloads/bird/data/final/starts_clean.csv",
        # Borrow this file's valid split instead of splitting data_file, for a
        # run trained with the same option. None otherwise.
        "split_file": "/home/fatemeh/Downloads/bird/data/final/starts.csv",
        "save_path": "/home/fatemeh/Downloads/bird/results",
        "model_exps": [199, 200],  # baseline first, then the model of interest
        # Input width per checkpoint; 7 means it was trained with add_magnitudes.
        # Anything not listed is 4.
        "in_channels": {"199": 7, "200": 7},
        # Checkpoint per run; the default is <exp>_best.pth. A fixed epoch
        # compares two runs as models, not as checkpoint ages.
        "checkpoints": {"199": "199_4000.pth", "200": "200_4000.pth"},
        "labels_to_use": [0, 1, 2, 3, 4, 5, 6, 8, 9],
        "seed": 32984,
        "train_per": 0.9,
        "glen": 20,
        "flag_delta": 0.10,  # mark a class whose F1 moved at least this much
        "pitches": [20, 45, 70, 90],
        "n_so3": 20,
    }
    main(OmegaConf.create(config))
