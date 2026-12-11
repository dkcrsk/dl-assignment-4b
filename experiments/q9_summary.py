"""Q9: summarize results/q9_cora*.csv, select the learning rate, make the plot.

Selection rule: per variant, the learning rate with the highest mean
validation accuracy after the last (100th) epoch, averaged over the seeds.
Writes results/q9_cora_summary.csv and figures/q9_cora_curves.pdf.
"""
import sys; sys.path.append(".")
import csv
from collections import defaultdict
from statistics import mean, pstdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = list(csv.DictReader(open("results/q9_cora.csv")))
groups = defaultdict(list)
for r in runs:
    groups[(r["variant"], float(r["lr"]))].append(r)

rows = []
for (variant, lr), rs in sorted(groups.items()):
    f = lambda k: [float(r[k]) for r in rs]
    rows.append(dict(variant=variant, lr=lr, n_seeds=len(rs),
                     final_val=mean(f("final_val")), final_val_sd=pstdev(f("final_val")),
                     best_val=mean(f("best_val")), best_epoch=mean(f("best_epoch")),
                     final_train_acc=mean(f("final_train_acc")),
                     final_train_loss=mean(f("final_train_loss")),
                     test=mean(f("test_acc")), test_sd=pstdev(f("test_acc")),
                     min_test=min(f("test_acc")), min_val=min(f("final_val"))))
chosen = {}
for v in sorted({r["variant"] for r in rows}):
    best = max((r for r in rows if r["variant"] == v), key=lambda r: r["final_val"])
    chosen[v] = best["lr"]
for r in rows:
    r["selected"] = int(chosen[r["variant"]] == r["lr"])

with open("results/q9_cora_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
for r in rows:
    print("%-10s lr=%-6g val %.3f±%.3f best %.3f (ep %.0f) train_acc %.3f "
          "test %.3f±%.3f%s" % (r["variant"], r["lr"], r["final_val"],
          r["final_val_sd"], r["best_val"], r["best_epoch"], r["final_train_acc"],
          r["test"], r["test_sd"], "  <- selected" if r["selected"] else ""))

# ---- plot: training loss and validation accuracy per epoch (selected lr) ----
curves = list(csv.DictReader(open("results/q9_cora_curves.csv")))
style = {"plain": ("#257de0", "no regularization"),
         "dropout_wd": ("#f47230", "dropout 0.5 + weight decay")}
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5))
for variant, (color, label) in style.items():
    if variant not in chosen:
        continue
    lr = chosen[variant]
    sel = [c for c in curves if c["variant"] == variant and float(c["lr"]) == lr]
    seeds = sorted({c["seed"] for c in sel})
    for ax, key in zip(axes, ["train_loss", "val_acc"]):
        per_seed = []
        for s in seeds:
            pts = [(int(c["epoch"]), float(c[key])) for c in sel if c["seed"] == s]
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color,
                    lw=0.8, alpha=0.3)
            per_seed.append([p[1] for p in pts])
        avg = [mean(v) for v in zip(*per_seed)]
        ax.plot(range(1, len(avg) + 1), avg, color=color, lw=2,
                label="%s (lr %g)" % (label, lr))
axes[0].set_title("Training loss", fontsize=9, loc="left")
axes[1].set_title("Validation accuracy", fontsize=9, loc="left")
axes[1].axhline(0.75, color="#999999", lw=1, ls="--")
axes[1].text(2, 0.76, "0.75", color="#666666", fontsize=8, ha="left", va="bottom")
axes[1].set_ylim(0, 0.85)
for ax in axes:
    ax.set_xlabel("Epoch", fontsize=8)
    ax.set_xlim(0, 100)
    ax.grid(color="#e5e5e5", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#666666", labelsize=7)
axes[1].legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig("figures/q9_cora_curves.pdf")
fig.savefig("figures/q9_cora_curves.png", dpi=150)
print("selected:", chosen)
