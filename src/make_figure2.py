"""Figure 2: false-positive rate on benign Tanglish under three training regimes.

Reads results/benign_results.json (python3 src/benign_experiments.py).
Run:  python3 src/make_figure2.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from common import RESULTS
from experiments import INDIAN_GROUPS


def main():
    B = json.loads((RESULTS / "benign_results.json").read_text())
    serif = [f for f in ("Times New Roman", "Linux Libertine O", "Liberation Serif", "DejaVu Serif")
             if any(f == x.name for x in font_manager.fontManager.ttflist)]
    plt.rcParams["font.family"] = serif[0] if serif else "serif"
    plt.rcParams["font.size"] = 10

    models = list(B["exp4"])

    def pooled(m):
        x = sum(B["exp6"][g][m]["with_benign"]["ta"]["flagged"] for g in INDIAN_GROUPS)
        n = sum(B["exp6"][g][m]["with_benign"]["ta"]["n"] for g in INDIAN_GROUPS)
        return x / n

    series = [("UCI only (Exp. 4)", [B["exp4"][m]["ta"]["rate"] for m in models]),
              ("+ Tanglish scams (Exp. 5)", [B["exp5"][m]["ta"]["rate"] for m in models]),
              ("+ Tanglish scams + benign Tanglish (Exp. 6)", [pooled(m) for m in models])]
    shades, hatches = ["#bdbdbd", "#3a3a3a", "#ffffff"], ["", "", "//"]
    x, w = np.arange(len(models)), 0.26
    fig, ax = plt.subplots(figsize=(7.0, 3.1), dpi=250)
    for i, (label, vals) in enumerate(series):
        bars = ax.bar(x + (i - 1) * w, [100 * v for v in vals], w, label=label, color=shades[i],
                      edgecolor="black", linewidth=0.5, hatch=hatches[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, 100 * v + 1.2, f"{100 * v:.1f}", ha="center",
                    va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["MNB", "LR", "SVM", "RF", "SVM (char)"])
    ax.set_ylabel("Benign Tanglish flagged (%)")
    ax.set_ylim(0, 90)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.3)
    ax.legend(ncol=3, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    plt.tight_layout()
    out = RESULTS / "figure2_benign_fpr.png"
    plt.savefig(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
