"""Every model on every species: coarse accuracy, and the confusion matrices.

Models, all at epoch 4000 (`<exp>_4000.pth`), 3 seeds each, all with rotation:

- one species, no coarse head: gull exp199, 201, 202; spoonbill exp206, 208,
  209. Their fine class is mapped to its coarse group; spoonbill drink has none.
- species-heads models (`scripts/train_species_heads.py`), species token
  dropped: gull + spoonbill exp216, 218, 220; all three exp222-224; gull +
  goose exp225-227; spoonbill + goose exp228-230; with the goose groups of
  Jan, geese only exp231-233 and all three exp234-236.

`table` picks the goose coarse groups the models are scored by:

- "first": `COARSE` of the training script, as exp222-230 were trained:
  Grooming land inactive; Drinking, Antagonistic behaviour and Foraging
  (sitting) left out.
- "jan": `COARSE_JAN`, Jan's categories, as exp231-236 were trained: those four
  land active, and only spoonbill drink left out.

Each model is scored on the same segments: the valid split of each species
(gull 438 segments, spoonbill 505, goose the transition labels of 3 videos),
and "goose, clean", the clean labels of those 3 goose videos. A species the
model never saw is "unseen".

Coarse accuracy %: the share of segments given their label's coarse group.

Prints one table, trained on (rows) by tested on (columns), mean (min-max) of
the 3 seeds. Writes in `out_dir`, per row, one figure: per test set and seed,
the coarse confusion matrix in segments; the orange box is the expected group.

  /home/fatemeh/miniconda3/envs/bird/bin/python exps/eval_species_transfer.py \\
    > <out_dir>/report.txt
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
sys.path.insert(0, str(root / "exps"))
import eval_joint as ej  # noqa: E402
import train_joint as tj  # noqa: E402
import train_species_heads as ths  # noqa: E402
from eval_labeled import as_markdown  # noqa: E402

from behavior import data as bd  # noqa: E402
from behavior import model as bm  # noqa: E402

FIRST_DROP = ["drink", "Drinking", "Antagonistic behaviour", "Foraging (sitting)"]


def goose_clean(cfg, device):
    """The goose valid videos with the clean labels: model input, label names.

    The same preparation as `behavior/data.py::load_csv_pandas` and
    `BirdDataset`: rules 7-9 of `docs/methods.md`, then the magnitude channels.
    """
    sp = cfg.species.goose
    codes = sorted(sp.labels)
    _, ldts = bd.load_csv_pandas(sp.data_file, codes, glen=cfg.glen)
    _, valid = tj.species_split(cfg, sp, ldts[:, 0].astype(int), device)
    keys = bd.burst_keys(sp.data_file, codes, glen=cfg.glen)
    videos = {keys[i][1] for i in valid}  # video start, UTC, whole seconds
    df = pd.read_csv(cfg.goose_segments).sort_values(["segment", "time_utc"])
    start = pd.to_datetime(df.video_start_cest, format="ISO8601") - pd.Timedelta(
        hours=2
    )
    in_valid = start.dt.floor("s").dt.strftime("%Y-%m-%d %H:%M:%S").isin(videos)
    df = df[(df.set == "clean") & in_valid & ~df.label.isin(cfg.drop)]
    df = df[df.speed < 30]  # rule 7; one speed per segment
    x = df[["x", "y", "z", "speed"]].to_numpy().reshape(-1, cfg.glen, 4)
    x[:, :, :3] = np.clip(x[:, :, :3], -2, 2)  # rule 8
    x[:, :, 3] /= 22.3012351755624  # rule 9
    x = bd.add_magnitude_features(x).transpose(0, 2, 1)
    names = df.label.to_numpy()[:: cfg.glen]
    return torch.tensor(x, dtype=torch.float32, device=device), names


@torch.no_grad()
def coarse_guess(cfg, row, exp, x, device):
    """Coarse group name per segment, from one model."""
    checkpoint = f"{exp}_{cfg.epoch}.pth"
    to_group = {n: g for g, labels in cfg.coarse.items() for n in labels}
    if row.kind == "single":  # fine class, mapped to its group
        c = OmegaConf.merge(cfg, {"model": cfg.single_model})
        names = ej.species_guess(c, row.species[0], checkpoint, x, device)
        return np.array([to_group.get(n, "none") for n in names])
    # the heads as trained: its species, in order, and its dropped labels
    c = OmegaConf.merge(cfg, {"model": cfg.heads_model, "drop": row.drop})
    c.species = {s: cfg.species[s] for s in row.species}
    model = ths.build_model(c, device)
    bm.load_model(Path(cfg.save_path) / checkpoint, model, device)
    model.eval()
    out = model(x, torch.full((len(x),), -1, device=device))  # token dropped
    return np.array(list(cfg.coarse))[out["coarse"].argmax(1).cpu().numpy()]


def plot_row(cfg, row, tables, path):
    """Per test set (rows of panels) and seed (columns): label by coarse group."""
    to_group = {n: g for g, labels in cfg.coarse.items() for n in labels}
    tests = list(tables)
    exps = list(tables[tests[0]])
    heights = [len(tables[s][exps[0]]) for s in tests]
    fig, axes = plt.subplots(
        len(tests),
        len(exps),
        figsize=(5 * len(exps), 0.4 * sum(heights) + 2),
        height_ratios=heights,
        squeeze=False,
        layout="constrained",
    )
    for i, s in enumerate(tests):
        for j, e in enumerate(exps):
            t, ax = tables[s][e], axes[i, j]
            share = t.div(t.sum(axis=1), axis=0)
            ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            for r, label in enumerate(t.index):
                for c in range(t.shape[1]):
                    color = "white" if share.iat[r, c] > 0.5 else "black"
                    ax.text(c, r, t.iat[r, c], ha="center", va="center", color=color)
                k = list(t.columns).index(to_group[label])
                ax.add_patch(
                    plt.Rectangle((k - 0.5, r - 0.5), 1, 1, fill=False, ec="orange")
                )
            right = sum(t.at[lab, to_group[lab]] for lab in t.index)
            ax.set_title(f"{s}, exp{e}: {100 * right / t.values.sum():.1f}% right")
            ax.set_xticks(range(t.shape[1]), t.columns, rotation=20)
            ax.set_yticks(range(len(t)), t.index)
    fig.suptitle(f"Trained on {row}; number: segments; orange box: the expected group")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(cfg):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = ths.load(cfg, device)  # every species, with the split of training
    tests = {s: (data[s]["valid"]["x"], data[s]["valid"]["names"]) for s in data}
    tests["goose, clean"] = goose_clean(cfg, device)
    groups = list(cfg.coarse)
    rows = []
    for name, row in cfg.rows.items():
        cells, tables = {}, {}
        for test, (x, labels) in tests.items():
            seen = test.split(",")[0] in row.species
            expected = np.array(
                [g for n in labels for g, ls in cfg.coarse.items() if n in ls]
            )
            order = ths.by_group(cfg, sorted(set(labels)))
            accs, tables[test] = [], {}
            for e in row.exps:
                guess = coarse_guess(cfg, row, e, x, device)
                accs.append(100 * np.mean(guess == expected))
                cols = groups + (["none"] if "none" in guess else [])
                tables[test][e] = pd.crosstab(
                    pd.Categorical(labels, order),
                    pd.Categorical(guess, cols),
                    dropna=False,
                )
            cell = f"{np.mean(accs):.1f} ({min(accs):.1f}-{max(accs):.1f})"
            cells[test] = cell + ("" if seen else ", unseen")
            print(
                f"{name}, on {test} ({len(labels)} segments"
                f"{'' if seen else ', unseen'}): "
                + ", ".join(f"exp{e} {a:.2f}" for e, a in zip(row.exps, accs))
            )
        rows.append({"trained on": name, **cells})
        stem = name.replace(" + ", "_").replace(", ", "_").replace(" ", "_")
        plot_row(cfg, name, tables, out_dir / f"{stem}.png")
    print(
        f"\nCoarse accuracy %, goose groups {cfg.table}, epoch 4000, "
        "mean (min-max) of 3 seeds, token dropped"
    )
    print(as_markdown(pd.DataFrame(rows)))


def row(kind, species, exps, drop=FIRST_DROP):
    """One trained-on row: model kind, species in the trained order, runs."""
    return {"kind": kind, "species": species, "exps": exps, "drop": drop}


if __name__ == "__main__":
    three = ["gull", "spoonbill", "goose"]
    tables = {
        "first": {
            "coarse": ths.COARSE,
            "drop": FIRST_DROP,
            "out_dir": "/home/fatemeh/Downloads/bird/results/species_transfer",
            "rows": {
                "gull": row("single", ["gull"], [199, 201, 202]),
                "spoonbill": row("single", ["spoonbill"], [206, 208, 209]),
                "gull + spoonbill": row(
                    "heads", ["gull", "spoonbill"], [216, 218, 220]
                ),
                "gull + goose": row("heads", ["gull", "goose"], [225, 226, 227]),
                "spoonbill + goose": row(
                    "heads", ["spoonbill", "goose"], [228, 229, 230]
                ),
                "all three": row("heads", three, [222, 223, 224]),
            },
        },
        "jan": {
            "coarse": ths.COARSE_JAN,
            "drop": ["drink"],
            "out_dir": "/home/fatemeh/Downloads/bird/results/species_transfer_jan",
            "rows": {
                "gull": row("single", ["gull"], [199, 201, 202]),
                "spoonbill": row("single", ["spoonbill"], [206, 208, 209]),
                "gull + spoonbill": row(
                    "heads", ["gull", "spoonbill"], [216, 218, 220]
                ),
                "all three, first groups": row("heads", three, [222, 223, 224]),
                "goose": row("heads", ["goose"], [231, 232, 233], ["drink"]),
                "all three": row("heads", three, [234, 235, 236], ["drink"]),
            },
        },
    }
    table = "jan"  # "first" or "jan"
    config = {
        "table": table,
        **tables[table],
        "save_path": "/home/fatemeh/Downloads/bird/results",
        "goose_segments": "/home/fatemeh/Downloads/bird/data/brent_goose_final/"
        "brent_goose_segments_v2.csv",
        "epoch": 4000,
        # as in scripts/train_species_heads.py: data, split, models
        "species": {
            **tj.species_config(tj.GULL_TO_SEPARATE, tj.SPOONBILL_TO_SEPARATE),
            "goose": {
                "data_file": "/home/fatemeh/Downloads/bird/data/brent_goose_final/"
                "brent_goose_starts.csv",
                "labels": ths.GOOSE_NAMES,
                "split_by": "fix",
                "check_exp": None,
                "to_joint": {n: [n] for n in ths.GOOSE_NAMES.values()},
            },
        },
        "glen": 20,
        "train_per": 0.9,
        "split_seed": 32984,
        "add_magnitudes": True,
        "heads_model": {
            "name": "BirdModelSpeciesHeads",
            "parameters": {"in_channels": 7, "mid_channels": 20, "dropout": 0.15},
        },
        "single_model": {
            "name": "BirdModelSmallDilated",
            "parameters": {"in_channels": 7, "mid_channels": 20, "dropout": 0.15},
        },
        "check_model": {  # for the split check of ths.load
            "name": "BirdModelSmallDilated",
            "parameters": {"in_channels": 7, "mid_channels": 20, "dropout": 0.15},
        },
    }
    main(OmegaConf.create(config))
