"""Every model on every species: coarse accuracy, and the confusion matrices.

Models, all at epoch 4000 (`<exp>_4000.pth`), 3 seeds each, all with rotation:

- one species, no coarse head: gull exp199, 201, 202; spoonbill exp206, 208,
  209. Their fine class is mapped to its coarse group (`COARSE` of
  `scripts/train_species_heads.py`); spoonbill drink has none.
- species-heads models (`scripts/train_species_heads.py`), species token
  dropped: gull + spoonbill exp216, 218, 220; all three exp222-224; gull +
  goose exp225-227; spoonbill + goose exp228-230.

Each model is scored on the valid split of each species, the same segments for
every model, so the cells of a column can be compared: gull 438 segments,
spoonbill 505 (79 fixes), goose 1781 (3 videos). A species the model never saw
is "unseen". Goose: the transition labels; Drinking, Antagonistic behaviour and
Foraging (sitting) are left out, as spoonbill drink.

Coarse accuracy %: the share of segments given their label's coarse group.

Prints one table, trained on (rows) by tested on (columns), mean (min-max) of
the 3 seeds; "unseen" marks a species the model never saw. Writes in
`out_dir`, per row, one figure: per species and seed, the coarse confusion
matrix in segments; the orange box is the expected group.

  /home/fatemeh/miniconda3/envs/bird/bin/python exps/eval_species_transfer.py \\
    > /home/fatemeh/Downloads/bird/results/species_transfer/report.txt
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

from behavior import model as bm  # noqa: E402


@torch.no_grad()
def coarse_guess(cfg, kind, trained, exp, x, device):
    """Coarse group name per segment, from one model."""
    checkpoint = f"{exp}_{cfg.epoch}.pth"
    if kind == "single":  # fine class, mapped to its group
        c = OmegaConf.merge(cfg, {"model": cfg.single_model})
        names = ej.species_guess(c, trained[0], checkpoint, x, device)
        to_group = {n: g for g, labels in cfg.coarse.items() for n in labels}
        return np.array([to_group.get(n, "none") for n in names])
    c = OmegaConf.merge(cfg, {"model": cfg.heads_model})
    c.species = {s: cfg.species[s] for s in trained}  # in the trained order
    model = ths.build_model(c, device)
    bm.load_model(Path(cfg.save_path) / checkpoint, model, device)
    model.eval()
    out = model(x, torch.full((len(x),), -1, device=device))  # token dropped
    return np.array(list(cfg.coarse))[out["coarse"].argmax(1).cpu().numpy()]


def plot_row(cfg, row, tables, path):
    """Per species (rows of panels) and seed (columns): label by coarse group."""
    to_group = {n: g for g, labels in cfg.coarse.items() for n in labels}
    species = list(tables)
    exps = list(tables[species[0]])
    heights = [len(tables[s][exps[0]]) for s in species]
    fig, axes = plt.subplots(
        len(species),
        len(exps),
        figsize=(5 * len(exps), 0.4 * sum(heights) + 2),
        height_ratios=heights,
        squeeze=False,
        layout="constrained",
    )
    for i, s in enumerate(species):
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
    groups = list(cfg.coarse)
    rows = []
    for row, (kind, trained, exps) in cfg.rows.items():
        cells, tables = {}, {}
        for s in cfg.species:
            seen = s in trained
            x, names = data[s]["valid"]["x"], data[s]["valid"]["names"]
            expected = np.array(
                [g for n in names for g, ls in cfg.coarse.items() if n in ls]
            )
            order = ths.by_group(cfg, sorted(set(names)))
            accs, tables[s] = [], {}
            for e in exps:
                guess = coarse_guess(cfg, kind, list(trained), e, x, device)
                accs.append(100 * np.mean(guess == expected))
                cols = groups + (["none"] if "none" in guess else [])
                t = pd.crosstab(
                    pd.Categorical(names, order),
                    pd.Categorical(guess, cols),
                    dropna=False,
                )
                tables[s][e] = t
            cell = f"{np.mean(accs):.1f} ({min(accs):.1f}-{max(accs):.1f})"
            cells[s] = cell + ("" if seen else ", unseen")
            print(
                f"{row}, on {s} ({len(names)} segments, {'valid split' if seen else 'valid split, unseen'}): "
                f"{', '.join(f'exp{e} {a:.2f}' for e, a in zip(exps, accs))}"
            )
        rows.append({"trained on": row, **cells})
        plot_row(
            cfg,
            row,
            tables,
            out_dir / f"{row.replace(' + ', '_').replace(' ', '_')}.png",
        )
    print("\nCoarse accuracy %, epoch 4000, mean (min-max) of 3 seeds, token dropped")
    print(as_markdown(pd.DataFrame(rows)))


if __name__ == "__main__":
    base = ths.__dict__  # COARSE and GOOSE_NAMES of the training script
    config = {
        "save_path": "/home/fatemeh/Downloads/bird/results",
        "out_dir": "/home/fatemeh/Downloads/bird/results/species_transfer",
        "epoch": 4000,
        # trained on: kind, species in the trained order, runs
        "rows": {
            "gull": ["single", ["gull"], [199, 201, 202]],
            "spoonbill": ["single", ["spoonbill"], [206, 208, 209]],
            "gull + spoonbill": ["heads", ["gull", "spoonbill"], [216, 218, 220]],
            "gull + goose": ["heads", ["gull", "goose"], [225, 226, 227]],
            "spoonbill + goose": ["heads", ["spoonbill", "goose"], [228, 229, 230]],
            "all three": ["heads", ["gull", "spoonbill", "goose"], [222, 223, 224]],
        },
        # as in scripts/train_species_heads.py: data, split, groups, models
        "species": {
            **tj.species_config(tj.GULL_TO_SEPARATE, tj.SPOONBILL_TO_SEPARATE),
            "goose": {
                "data_file": "/home/fatemeh/Downloads/bird/data/brent_goose_final/"
                "brent_goose_starts.csv",
                "labels": base["GOOSE_NAMES"],
                "split_by": "fix",
                "check_exp": None,
                "to_joint": {n: [n] for n in base["GOOSE_NAMES"].values()},
            },
        },
        "coarse": base["COARSE"],
        "drop": ["drink", "Drinking", "Antagonistic behaviour", "Foraging (sitting)"],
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
