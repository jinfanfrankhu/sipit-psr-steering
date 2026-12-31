"""Plot results/gate.json -> results/gate.png (same figure run_gate.py draws, rebuilt from the summary)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
g = json.loads((r / "gate.json").read_text())
colors = {"prompted": "#2a6f97", "paraphrase": "#55a630", "neg-instruction": "#e09f3e", "unsteered": "#9d0208"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, metric in zip(axes, ("certified", "recovered")):
    for arm, c in colors.items():
        y = g["rates"][arm][metric]
        ax.plot(range(len(y)), y, marker="o", ms=3, label=arm, color=c)
    for l in g["eligible_layers"]:
        ax.axvspan(l - 0.5, l + 0.5, color="#cccccc", alpha=0.4, lw=0)
    ax.set_title(metric)
    ax.set_xlabel("layer (0-indexed)")
    ax.set_ylim(-0.02, 1.02)
axes[0].set_ylabel("rate over 320 positions")
axes[1].legend(frameon=False, fontsize=8)
fig.suptitle("Gate: token recovery vs prompted state (shaded = eligible layers)")
fig.tight_layout()
fig.savefig(r / "gate.png", dpi=150)
