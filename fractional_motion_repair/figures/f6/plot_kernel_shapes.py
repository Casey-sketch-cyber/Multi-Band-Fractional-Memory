"""Render F6 from the published checkpoint-aggregate tap profiles."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullLocator


METHODS = (("B3_K5", "ECB-TGL", "#216d72"), ("B3_K6", "ECB-Free", "#4f8186"))
INIT = "#6c7680"
TGL_Y_FLOOR = 1e-8
FIELDS = (
    "initial_weight",
    "selected_mean_weight",
    "selected_median_weight",
    "selected_p10_weight",
    "selected_p90_weight",
)


def load_profiles(path: Path) -> dict:
    profiles = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["method"], int(row["band"]), int(row["lag_frames"]))
            values = tuple(float(row[field]) for field in FIELDS)
            if key in profiles or int(row["checkpoints"]) != 15:
                raise ValueError(f"Repeated or incomplete profile record: {key}")
            _, _, median, low, high = values
            if not np.isfinite(values).all() or min(values) <= 0 or not low <= median <= high:
                raise ValueError(f"Invalid tap summary: {key}")
            profiles[key] = values
    expected = set(product((method[0] for method in METHODS), range(1, 4), range(97)))
    if set(profiles) != expected:
        raise ValueError("Expected 97 taps for each of three bands of both methods")
    groups = {
        (method, band): np.asarray([profiles[method, band, lag] for lag in range(97)])
        for method, band in product((item[0] for item in METHODS), range(1, 4))
    }
    for weights in groups.values():
        np.testing.assert_allclose(weights[:, :2].sum(axis=0), 1, rtol=0, atol=3e-7)
    return {key: weights[:, (0, 2, 3, 4)] for key, weights in groups.items()}


def draw(profiles: dict, out_dir: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 6.5, "axes.titlesize": 8, "axes.labelsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#7b888e", "axes.linewidth": 0.6,
        "text.color": "#27333d", "axes.labelcolor": "#27333d", "pdf.fonttype": 42,
        "xtick.color": "#27333d", "ytick.color": "#27333d",
        "mathtext.fontset": "dejavusans", "timezone": "UTC",
    })
    lags = np.arange(97)
    figure, axes = plt.subplots(2, 3, figsize=(523.559 / 72, 203 / 72), sharex=True, sharey="row")
    figure.subplots_adjust(left=0.125, right=0.988, bottom=0.26, top=0.921, wspace=0.16, hspace=0.25)
    for row, (method, title, color) in enumerate(METHODS):
        if method == "B3_K5":
            floor = TGL_Y_FLOOR
        else:
            smallest = min(float(profiles[method, band].min()) for band in range(1, 4))
            floor = 10.0 ** np.floor(np.log10(smallest))
        for band, axis in enumerate(axes[row], 1):
            initial, median, low, high = profiles[method, band].T
            axis.set_yscale("log")
            axis.set_ylim(floor, 1.15)
            axis.set_xlim(0, 96)
            axis.set_xticks([0, 24, 48, 72, 96])
            if method == "B3_K5":
                axis.set_yticks([TGL_Y_FLOOR, 1e-6, 1e-4, 1e-2, 1.0])
            else:
                axis.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
            axis.yaxis.set_minor_locator(NullLocator())
            axis.tick_params(axis="both", length=2.2, width=0.55, pad=2)
            axis.grid(axis="y", color="#c9d0d3", linewidth=0.45, alpha=0.7)
            axis.set_axisbelow(True)
            axis.fill_between(lags, low, high, color=color, alpha=0.19, linewidth=0)
            axis.plot(lags, initial, color=INIT, linewidth=1.1, linestyle=(0, (3.4, 2.0)))
            axis.plot(lags, median, color=color, linewidth=1.25)
            if row == 0:
                axis.set_title(f"Band {band}", fontweight="bold", pad=4)
            if band == 1:
                axis.set_ylabel(f"{title}\nNormalized tap weight")
    figure.text(0.556, 0.112, "Absolute lag (frames)", ha="center", va="center")
    figure.legend(
        handles=[
            Line2D([], [], color=INIT, linestyle=(0, (3.4, 2.0)), linewidth=1.1, label="Initialization"),
            Line2D([], [], color=METHODS[0][2], linewidth=1.25, label="Checkpoint median"),
            Patch(color=METHODS[0][2], alpha=0.19, label="10th–90th percentiles"),
        ],
        loc="lower center", bbox_to_anchor=(0.556, 0.008), ncol=3, frameon=False,
        handlelength=2.7, columnspacing=1.5,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_dir / "figure6_kernel_shapes.pdf", metadata={"CreationDate": None})
    figure.savefig(out_dir / "figure6_kernel_shapes.png", dpi=300, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    draw(load_profiles(args.profiles), args.out_dir)
