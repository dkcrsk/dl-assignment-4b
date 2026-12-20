"""Q16 plot: training loss and validation accuracy per epoch on PROTEINS.

Reads results/q16_proteins_curves.csv; for every variant draws the mean over
seeds (line) and min-max over seeds (band). Saves
<out>.png and <out>.pdf (default figures/q16_proteins_curves).
    python experiments/q16_plot.py                     # all variants
    python experiments/q16_plot.py --variants plain    # only some
    python experiments/q16_plot.py --out figures/q16_variants
"""
import sys; sys.path.append(".")
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--variants", nargs="+", default=None)
parser.add_argument("--out", default="figures/q16_proteins_curves")
args = parser.parse_args()

df = pd.read_csv("results/q16_proteins_curves.csv")
variants = args.variants or list(dict.fromkeys(df["variant"]))

fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 3.6))
for v in variants:
    g = df[df["variant"] == v].groupby("epoch")
    n_seeds = df[df["variant"] == v]["seed"].nunique()
    label = "%s (%d seed%s)" % (v, n_seeds, "" if n_seeds == 1 else "s")
    for ax, col in [(ax_loss, "train_loss"), (ax_acc, "val_acc")]:
        stats = g[col].agg(["mean", "min", "max"])
        line, = ax.plot(stats.index, stats["mean"], lw=1, label=label)
        if n_seeds > 1:
            ax.fill_between(stats.index, stats["min"], stats["max"],
                            color=line.get_color(), alpha=0.2, lw=0)

ax_loss.set(xlabel="epoch", ylabel="training loss (BCE)",
            title="Training loss")
ax_acc.set(xlabel="epoch", ylabel="validation accuracy",
           title="Validation accuracy")
ax_acc.axhline(0.7, color="grey", ls="--", lw=0.8)
for ax in (ax_loss, ax_acc):
    ax.grid(alpha=0.3)
ax_acc.legend(fontsize=8, loc="lower right")
fig.tight_layout()

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(args.out + "." + ext, dpi=200)
print("saved %s.png/.pdf" % args.out)
