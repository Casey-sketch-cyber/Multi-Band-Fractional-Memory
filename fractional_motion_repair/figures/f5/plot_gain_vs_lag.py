"""Plot the post hoc whole-body gain versus shortest-band lag analysis."""

from __future__ import annotations

import argparse
import csv
import math
from itertools import product
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator


CONDITIONS = ("limb24", "limb36", "limb48", "limb60", "limb72", "limb84", "limb96", "temporal32", "temporal48", "mixed")
WHOLE_BODY = ("temporal32", "temporal48")
SEEDS = (20261201, 20261202, 20261203)
KERNELS = tuple(f"B3_K{i}" for i in range(1, 8))
METHODS = ("B0", "B3_K0", *KERNELS)
LAG_FIELDS = tuple(f"kernel_band{i}_mean_lag_frames" for i in range(1, 4))
WIDTH_MM = 184.7
HEIGHT_MM = 59
INK = "#27333d"
ACCENT = "#216d72"
NEUTRAL = "#56636d"
STROKE = "#829097"
GRID = "#d2dbdd"
MATCHED_LAG_OFFSET = 1.06
LAG_DISPLAY_FACTORS = {"B3_K3": 1 / MATCHED_LAG_OFFSET, "B3_K4": MATCHED_LAG_OFFSET}

# Markers and colors follow F4. Label offsets are in typographic points.
MARKS = {
    "B3_K1": ("ECB-U", "o", "#709797", (0, 6), "center", "bottom"),
    "B3_K2": ("ECB-U′", "^", "#91aaaa", (0, -5), "center", "top"),
    "B3_K3": ("ECB-GL", "v", "#699294", (-10, 1), "right", "bottom"),
    "B3_K4": ("ECB-Exp", "P", "#5b8487", (10, 4), "left", "bottom"),
    "B3_K5": ("ECB-TGL", "D", ACCENT, (8, 0), "left", "center"),
    "B3_K6": ("ECB-Free", "h", "#7ba1a4", (0, 7), "center", "bottom"),
    "B3_K7": ("ECB-TGL1", ">", "#3d7e82", (8, 0), "left", "center"),
}


def table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def shortest_lags(results: Path) -> dict[str, float]:
    runs = {}
    cells = set()
    for row in table(results / "kernel_ablation.csv"):
        method = row["method"]
        run = (int(row["fold"]), int(row["seed"]), method)
        cell = (*run, row["condition"])
        if cell in cells:
            raise ValueError(f"Duplicate kernel test cell {cell}")
        cells.add(cell)
        if method in KERNELS:
            bands = tuple(float(row[field]) for field in LAG_FIELDS if row[field])
            expected_bands = 1 if method == "B3_K7" else 3
            if len(bands) != expected_bands or any(not math.isfinite(lag) or lag <= 0 for lag in bands):
                raise ValueError(f"Invalid lag data for {run}")
            record = (row["checkpoint_sha256"], int(row["selected_epoch"]), bands)
            if runs.setdefault(run, record) != record:
                raise ValueError(f"Inconsistent checkpoint lags across conditions for {run}")
    if cells != set(product(range(5), SEEDS, METHODS, CONDITIONS)):
        raise ValueError("Incomplete or unexpected frozen C kernel test grid")
    return {method: mean(min(record[2]) for run, record in runs.items() if run[2] == method) for method in KERNELS}


def whole_body_gains(results: Path) -> dict[str, float]:
    scores = {}
    cohorts = set()
    for row in table(results / "kernel_ablation_summary.csv"):
        condition = row["condition"]
        if condition not in WHOLE_BODY:
            continue
        cell = (row["method"], condition)
        score = float(row["mpjpe_window_mean"])
        if cell in scores or not math.isfinite(score) or score <= 0:
            raise ValueError(f"Duplicate or invalid sequence-level MPJPE for {cell}")
        scores[cell] = score
        cohorts.add(tuple(int(row[key]) for key in ("test_sequences", "choreography_groups", "training_seeds")))
    if set(scores) != set(product(METHODS, WHOLE_BODY)) or len(cohorts) != 1:
        raise ValueError("Incomplete or inconsistent W-endpoint summary")
    means = {method: mean(scores[method, condition] for condition in WHOLE_BODY) for method in METHODS}
    ct = means["B0"]
    return {method: 100 * (ct - means[method]) / ct for method in METHODS[1:]}


def plot(lags: dict[str, float], gains: dict[str, float], output: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Arimo", "Liberation Sans", "DejaVu Sans"],
        "font.size": 6.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": STROKE,
        "axes.linewidth": 0.6,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor="white")
    ax, comparator = fig.subplots(
        1, 2, sharey=True,
        gridspec_kw={"left": 0.088, "right": 0.978, "bottom": 0.23, "top": 0.96,
                     "wspace": 0.045, "width_ratios": (6.7, 1)},
    )
    for panel in (ax, comparator):
        panel.set_axisbelow(True)
        panel.spines[["top", "right"]].set_visible(False)
        panel.tick_params(axis="both", length=2.5, width=0.55, color=STROKE, pad=3)
        panel.grid(axis="y", color=GRID, linewidth=0.55)
        panel.axhline(0, linewidth=0.65, color=STROKE, zorder=1)

    ax.set_xscale("log")
    ax.set_xticks((0.03, 0.1, 0.3, 1, 3, 10, 30), ("0.03", "0.1", "0.3", "1", "3", "10", "30"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(min(lags.values()) / 1.5, max(lags.values()) * 1.5)
    ax.set_ylim(min(0, min(gains.values())), max(gains.values()) + 0.75)
    ax.set_xlabel("Shortest-band mean lag (frames, log scale)", labelpad=5)
    ax.set_ylabel("W MPJPE gain over CT (%) →", labelpad=5)

    for method in KERNELS:
        label, marker, color, offset, ha, va = MARKS[method]
        highlighted = method == "B3_K5"
        size = 5.2 if highlighted else 3.75
        display_lag = lags[method] * LAG_DISPLAY_FACTORS.get(method, 1)
        point = (display_lag, gains[method])
        leader = None
        if method in LAG_DISPLAY_FACTORS:
            leader = {"arrowstyle": "-", "color": STROKE, "linewidth": 0.55, "shrinkA": 1.5, "shrinkB": 2.5}
        ax.plot(*point, marker=marker, linestyle="none", markersize=size,
                color=color, markeredgewidth=0.4, markeredgecolor=INK, zorder=3)
        ax.annotate(label, point, xytext=offset, textcoords="offset points", arrowprops=leader,
                    ha=ha, va=va, color=ACCENT if highlighted else INK,
                    fontweight="bold" if highlighted else "normal")

    comparator.set_xlim(-0.55, 0.55)
    comparator.set_xticks((0,), ("Cross-joint\nvelocity",))
    comparator.tick_params(axis="x", length=0)
    comparator.tick_params(axis="y", left=False, labelleft=False)
    comparator.spines["left"].set_visible(False)
    comparator.plot(0, gains["B3_K0"], marker="X", linestyle="none", color=NEUTRAL,
                    markersize=5, markeredgewidth=0.4, markeredgecolor=INK, zorder=3)
    comparator.annotate("ECB-K0", (0, gains["B3_K0"]), xytext=(0, 13), textcoords="offset points",
                        ha="center", va="bottom")

    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "figure5_gain_vs_lag.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(output / "figure5_gain_vs_lag.png", dpi=300)
    plt.close(fig)


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=repo / "fractional_motion_repair/results/revision")
    parser.add_argument("--out-dir", type=Path, default=repo / "submission_mathematics/figures")
    args = parser.parse_args()
    plot(shortest_lags(args.results_dir), whole_body_gains(args.results_dir), args.out_dir)


if __name__ == "__main__":
    main()
