"""The species-heads models (exp216-221) on the labeled brent goose segments.

The models were trained on gulls and spoonbills (`scripts/train_species_heads.py`).
A goose is a new species, so the species token is dropped. Input: the segments
of `scripts/data/prepare_brent_goose_data.py`, with the load-time rules of
`docs/methods.md` (rules 7-9) and the 3 magnitude channels. Each model is read
at epoch 4000, `<exp>_4000.pth`.

GPS speed (`speed`): while the tags recorded continuously, they fixed GPS once
every 300 s, so few segments have a fix within 2 s, the Ornitela rule of
`docs/methods.md` (the count is printed first).

- "nearest": the speed of the nearest fix, however far in time;
- "zero": speed 0 for every segment;
- "within 2 s": only the segments with a fix within 2 s.

Prints, per annotation set (clean, transition) and arm (rotation: exp216, 218,
220; none: exp217, 219, 221):

1. Per goose label: segments, and % of its segments in each coarse group, mean
   of the 3 runs. The expected group is in `GOOSE_COARSE`; Drinking,
   Antagonistic behaviour and Foraging (sitting) have none and are not scored.
2. Coarse accuracy %, per run: the share of the scored segments in their
   expected group, and the same without Swimming and Grooming.
3. Per goose label: the most frequent class of the gull head and of the
   spoonbill head, for the first run of the arm.

Writes in `out_dir/<speed>/`, per set: the confusion matrices of the coarse
head, one panel per run, in segments (`coarse_<set>.png` and `.csv`; the orange
box is the expected group), and the counts of the gull and spoonbill heads
(`gull_<set>.csv`, `spoonbill_<set>.csv`).

  /home/fatemeh/miniconda3/envs/bird/bin/python exps/eval_goose_heads.py \\
    > /home/fatemeh/Downloads/bird/results/goose_heads/<speed>.txt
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
import train_joint as tj  # noqa: E402
import train_species_heads as ths  # noqa: E402

from behavior import data as bd  # noqa: E402
from behavior import model as bm  # noqa: E402

GOOSE_COARSE = {
    "Flying": "fly",
    "Swimming": "water",
    "Resting": "land inactive",
    "Sitting": "land inactive",
    "Alert": "land inactive",
    "Grooming": "land inactive",  # as spoonbill stand-preen
    "Foraging (standing/walking)": "land active",
    "Walking": "land active",
}


def load_segments(cfg):
    """Segment table and model input N x 7 x 20, rules 7-9 of docs/methods.md."""
    df = pd.read_csv(cfg.data_file).sort_values(["segment", "time_utc"])
    n_seg, near = df.segment.nunique(), df[df.gps_gap_s <= 2].segment.nunique()
    print(f"{near} of {n_seg} segments have a GPS fix within 2 s; speed: {cfg.speed}")
    if cfg.speed == "zero":
        df["speed"] = 0.0
    if cfg.speed == "within 2 s":
        df = df[df.gps_gap_s <= 2]
    df = df[df.speed < 30]  # rule 7; one speed per segment, so whole segments go
    x = df[["x", "y", "z", "speed"]].to_numpy().reshape(-1, 20, 4)
    x[:, :, :3] = np.clip(x[:, :, :3], -2, 2)  # rule 8
    x[:, :, 3] /= 22.3012351755624  # rule 9
    x = bd.add_magnitude_features(x).transpose(0, 2, 1)
    segs = df.groupby("segment", sort=True).first().reset_index()
    return segs, torch.tensor(x, dtype=torch.float32)


@torch.no_grad()
def predict(cfg, exp, x, device):
    """Coarse group, gull class and spoonbill class per segment, token dropped."""
    model = ths.build_model(cfg, device)
    bm.load_model(Path(cfg.save_path) / f"{exp}_{cfg.epoch}.pth", model, device)
    model.eval()
    out = model(x.to(device), torch.full((len(x),), -1, device=device))
    names = {
        "coarse": list(cfg.coarse),
        "gull": ths.fine_classes(cfg, "gull"),
        "spoonbill": ths.fine_classes(cfg, "spoonbill"),
    }
    return {h: np.array(n)[out[h].argmax(1).cpu().numpy()] for h, n in names.items()}


def plot_coarse(tables, titles, path):
    """One panel per run: goose label by coarse group, in segments."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, t, title in zip(axes.flat, tables, titles):
        share = t.div(t.sum(axis=1), axis=0)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i, label in enumerate(t.index):
            for j in range(t.shape[1]):
                color = "white" if share.iat[i, j] > 0.5 else "black"
                ax.text(j, i, t.iat[i, j], ha="center", va="center", color=color)
            if label in GOOSE_COARSE:
                j = list(t.columns).index(GOOSE_COARSE[label])
                box = plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="orange")
                ax.add_patch(box)
        ax.set_xticks(range(t.shape[1]), t.columns, rotation=20)
        ax.set_yticks(range(t.shape[0]), t.index)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(cfg):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir) / cfg.speed.replace(" ", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    segs, x = load_segments(cfg)
    segs["expected"] = segs.label.map(GOOSE_COARSE)
    exps = [e for runs in cfg.arms.values() for e in runs]
    preds = {e: predict(cfg, e, x, device) for e in exps}
    for set_name in ["clean", "transition"]:
        keep = (segs.set == set_name).to_numpy()
        s = segs[keep]
        counts = {
            h: {e: pd.crosstab(s.label, preds[e][h][keep]) for e in exps}
            for h in ["coarse", "gull", "spoonbill"]
        }
        for e in exps:  # every coarse group as a column, also when never predicted
            counts["coarse"][e] = counts["coarse"][e].reindex(
                columns=list(cfg.coarse), fill_value=0
            )
        for h, tables in counts.items():
            pd.concat(tables, names=["exp"]).fillna(0).astype(int).to_csv(
                out_dir / f"{h}_{set_name}.csv"
            )
        titles = [f"{set_name}, exp{e}" for e in exps]
        plot_coarse(
            list(counts["coarse"].values()), titles, out_dir / f"coarse_{set_name}.png"
        )

        for arm, runs in cfg.arms.items():
            print(f"\n## {set_name}, {arm} (exp{', '.join(map(str, runs))})")
            # 1. % of each label's segments per coarse group, mean of the runs
            shares = [
                counts["coarse"][e].div(counts["coarse"][e].sum(axis=1), axis=0)
                for e in runs
            ]
            table = 100 * sum(shares) / len(shares)
            table.insert(0, "expected", s.groupby("label").expected.first())
            table.insert(0, "segments", s.label.value_counts())
            print(table.round(1).to_string())
            # 2. coarse accuracy on the labels with an expected group
            for name, labels in [
                ("all scored labels", GOOSE_COARSE),
                (
                    "without Swimming and Grooming",
                    [k for k in GOOSE_COARSE if k not in ("Swimming", "Grooming")],
                ),
            ]:
                scored = s.label.isin(labels).to_numpy()
                acc = [
                    100
                    * np.mean(preds[e]["coarse"][keep][scored] == s.expected[scored])
                    for e in runs
                ]
                print(
                    f"coarse accuracy %, {name}, {scored.sum()} segments: mean {np.mean(acc):.1f}, runs {', '.join(f'{a:.1f}' for a in acc)}"
                )
            # 3. most frequent fine class per label, first run of the arm
            for h in ["gull", "spoonbill"]:
                t = counts[h][runs[0]]
                top = [
                    f"{lab} {t.loc[lab].idxmax()} {100 * t.loc[lab].max() / t.loc[lab].sum():.0f}%"
                    for lab in t.index
                ]
                print(f"{h} head, exp{runs[0]}: " + "; ".join(top))


if __name__ == "__main__":
    config = {
        "save_path": "/home/fatemeh/Downloads/bird/results",
        "data_file": "/home/fatemeh/Downloads/bird/data/brent_goose_final/brent_goose_segments_v2.csv",
        "out_dir": "/home/fatemeh/Downloads/bird/results/goose_heads",
        "speed": "nearest",  # "nearest", "zero" or "within 2 s"
        "epoch": 4000,
        "arms": {"rotation": [216, 218, 220], "no rotation": [217, 219, 221]},
        # as in scripts/train_species_heads.py, for the heads and their classes
        "species": tj.species_config(tj.GULL_TO_SEPARATE, tj.SPOONBILL_TO_SEPARATE),
        "coarse": ths.COARSE,
        "drop": ["drink"],
        "model": {
            "name": "BirdModelSpeciesHeads",
            "parameters": {
                "in_channels": 7,
                "n_species": 2,
                "mid_channels": 20,
                "dropout": 0.15,
            },
        },
    }
    main(OmegaConf.create(config))
