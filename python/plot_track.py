"""Draw the replay figure from the CSV written by track.py."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from track import jitter


def plot(data, target):
    raw, filtered = data[:, 1:3], data[:, 3:5]
    a, b = jitter(raw), jitter(filtered)
    if not np.isfinite([a, b]).all() or a <= 0:
        raise ValueError("Need three valid positions and nonzero raw jitter.")
    bg, ink, dim, grid = "#0b202e", "#f1f9fa", "#adc8d0", "#254451"
    amber, teal = "#ffb463", "#60e9cf"
    fig = plt.figure(figsize=(12, 4.75), facecolor=bg, dpi=150)
    label = dict(color=ink, weight="bold", va="center")
    fig.text(0.048, 0.898, "Following the red cup", fontsize=22, **label)
    fig.text(
        0.05,
        0.797,
        f"Python replay   /   {len(raw)} samples   /   320 × 180 px",
        color=dim,
        fontsize=12,
    )
    ax = fig.add_axes([0.088, 0.177, 0.49, 0.509], facecolor=bg)
    ax.set_axisbelow(True)
    ax.grid(True, color=grid)
    ax.plot(*raw.T, lw=1.7, c=amber, ls=(0, (3, 3)), marker="o", ms=4)
    ax.plot(*filtered.T, c=teal, lw=2.4)
    ax.set_xlim(153, 224)
    ax.set_ylim(103, 54)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", length=0, pad=7, labelcolor=dim, labelsize=10)
    ax.set_xlabel("Horizontal position (px)", color=dim, fontsize=10, labelpad=7)
    ax.set_ylabel("Vertical position (px)", color=dim, fontsize=10, labelpad=9)
    for x, y, word, dx in [(*raw[0], "Start", -1), (*raw[-1], "Finish", 1)]:
        ax.text(x + dx, y + 7, word, color=ink, ha="center", size=10)
    fig.add_artist(Line2D([0.622, 0.622], [0.12, 0.88], color=grid, lw=1.2))
    fig.text(0.668, 0.852, "MEAN TRACKING JITTER", color=dim, weight="bold", size=11)
    for y, v, c, title in [
        (0.71, a, amber, "Raw detection"),
        (0.49, b, teal, "Kalman filter"),
    ]:
        fig.text(0.668, y, title, color=ink, size=12, va="center")
        fig.text(
            0.955,
            y,
            f"{v:.3f} px",
            color=c,
            size=12,
            weight="bold",
            va="center",
            ha="right",
        )
        fig.add_artist(
            Line2D(
                [0.668, 0.955],
                [y - 0.085] * 2,
                color=grid,
                lw=10,
                solid_capstyle="butt",
            )
        )
        fig.add_artist(
            Line2D(
                [0.668, 0.668 + 0.287 * v / max(a, b)],
                [y - 0.085] * 2,
                color=c,
                lw=10,
                solid_capstyle="butt",
            )
        )
    fig.text(
        0.665,
        0.2,
        f"{abs(100 * (1 - b / a)):.1f}% " + ("less" if b <= a else "more") + " jitter",
        size=20,
        **label,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as out:
        fig.savefig(out, format="png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--csv", type=Path, default=Path("runs/cup.csv"))
    cli.add_argument("--out", type=Path, default=Path("runs/trajectory.png"))
    options = cli.parse_args()
    plot(np.loadtxt(options.csv, delimiter=",", skiprows=1), options.out)
