"""Static chart for the README: true vs predicted SOH for each held-out battery (docs/soh_predictions.png)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL = "XGBoost"


def main():
    p = pd.read_csv(ROOT / "results" / "predictions.csv")
    p = p[p.model == MODEL]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, (b, g) in zip(axes, p.groupby("battery")):
        g = g.sort_values("cycle")
        ax.plot(g.cycle, 100 * g.soh_true, color="#222", lw=1.6, label="Measured SOH")
        ax.plot(g.cycle, 100 * g.soh_pred, color="#d95f02", lw=1.4, ls="--", label=f"{MODEL} prediction")
        ax.axhline(70, color="#888", lw=1, ls=":")
        ax.set_title(f"{b} (never seen in training)", fontsize=10)
        ax.set_xlabel("Discharge cycle")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("State of Health (%)")
    axes[0].text(2, 71, "end of life (70%)", fontsize=8, color="#666")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Leave-one-battery-out: predicted vs measured battery health (NASA cells)", fontsize=11)
    fig.tight_layout()
    out = ROOT / "docs" / "soh_predictions.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main()
