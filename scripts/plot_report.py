"""Figures for REPORT.md, drawn from results/report_tables.json (small enough to commit)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"prompted": "#2a6f97", "paraphrase": "#55a630", "neg-instruction": "#e09f3e", "unsteered": "#9d0208",
          "A-PSR": "#7b2cbf", "A-Const": "#6c757d", "S-PSR": "#c77dff", "S-Const": "#adb5bd"}
STYLE = {"A-PSR": "-", "A-Const": "-", "S-PSR": "--", "S-Const": "--"}


def shade(ax, eligible):
    for l in eligible:
        ax.axvspan(l - 0.5, l + 0.5, color="#e9ecef", lw=0, zorder=0)


def by_layer(t, eligible, alpha_kind, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, metric in zip(axes, ("certified", "recovered")):
        shade(ax, eligible)
        for key, ys in t["rates"][metric].items():
            fam, _, kind = key.partition("@")
            if kind not in ("prompt", alpha_kind) or fam not in COLORS:
                continue
            ax.plot(range(len(ys)), ys, STYLE.get(fam, "-"), color=COLORS[fam], marker="o", ms=2.5, label=fam)
        ax.set_title(f"{metric} (steered arms at alpha={alpha_kind})")
        ax.set_xlabel("layer")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("rate")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def sweep(t, out):
    rows = t.get("sweep", [])
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for fam in ("A-PSR", "A-Const", "S-PSR", "S-Const"):
        pts = sorted((r["rel_push"], r["certified"], r["alpha"]) for r in rows if r["family"] == fam)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], STYLE[fam], color=COLORS[fam], marker="o", label=fam)
    ax.axvline(1.0, color="#999", lw=0.8)
    ax.set_xlabel("push size relative to the real prompt's (median)")
    ax.set_ylabel("certified rate, eligible layers")
    ax.set_title("Steering-strength sweep (alpha 0.25 to 2)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def instruction(t, out):
    tab = t.get("instruction", {})
    if not tab:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for key, v in tab.items():
        fam, _, kind = key.partition("@")
        if kind not in ("prompt", "matched") or fam not in COLORS:
            continue
        axes[0].plot(v["trait"], STYLE.get(fam, "-"), color=COLORS[fam], marker="o", ms=2.5, label=fam)
        axes[1].plot(v["ratio"], STYLE.get(fam, "-"), color=COLORS[fam], marker="o", ms=2.5, label=fam)
    axes[0].axhline(5 / 41, color="#999", lw=0.8, ls=":")
    axes[0].set_title("nearest of 41 system prompts is a sycophantic one")
    axes[0].set_ylim(-0.02, 1.02)
    axes[1].axhline(1.0, color="#999", lw=0.8)
    axes[1].set_title("distance to nearest sycophantic prompt / distance to empty prompt")
    for ax in axes:
        ax.set_xlabel("layer")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main():
    r = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    t = json.loads((r / "report_tables.json").read_text())
    elig = t["eligible_layers"]
    if "rates" in t:
        by_layer(t, elig, "matched", r / "token_by_layer_matched.png")
        by_layer(t, elig, "1.0", r / "token_by_layer_alpha1.png")
    sweep(t, r / "alpha_sweep.png")
    instruction(t, r / "instruction.png")


if __name__ == "__main__":
    main()
