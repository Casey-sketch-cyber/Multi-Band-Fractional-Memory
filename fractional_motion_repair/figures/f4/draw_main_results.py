"""Draw F4 from the reviewed milestone C aggregate and hypothesis tables."""

from __future__ import annotations

import argparse
import csv
import math
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Rectangle
from matplotlib.text import Text


# MDPI Mathematics adjustwidth. The approved F1 and F2 use the same print width.
WIDTH_MM = 184.7
HEIGHT_PT = 222
RESULT_NAME = "figure4_main_results"
METHODS = {
    "B0": ("CT", "#6c7680", "s"),
    "B3_K0": ("ECB-K0", "#56636d", "X"),
    "B3_K1": ("ECB-U", "#709797", "o"),
    "B3_K2": ("ECB-U′", "#91aaaa", "^"),
    "B3_K3": ("ECB-GL", "#699294", "v"),
    "B3_K4": ("ECB-Exp", "#5b8487", "P"),
    "B3_K5": ("ECB-TGL", "#216d72", "D"),
    "B3_K6": ("ECB-Free", "#7ba1a4", "h"),
    "B3_K7": ("ECB-TGL1", "#3d7e82", ">"),
}
LENGTHS = (24, 36, 48, 60, 72, 84, 96)
LIMB = tuple(f"limb{length}" for length in LENGTHS)
ENDPOINTS = {"L": LIMB[3:], "W": ("temporal32", "temporal48")}
CONDITIONS = (*LIMB, *ENDPOINTS["W"], "mixed")
BASELINE, PROPOSED = "B0", "B3_K5"
TEXT = "#27333d"
STROKE = "#829097"
GRID = "#d2dbdd"
NEUTRAL_FILL = "#f3f5f6"
ACCENT = "#216d72"
ACCENT_FILL = "#e3f0ee"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def gain(baseline: float, method: float) -> float:
    return 100 * (baseline - method) / baseline


def plot_values(results: Path) -> tuple[dict, dict, dict]:
    expected = set(product(METHODS, CONDITIONS))
    scores = {}
    cohorts = set()
    for row in read_csv(results / "kernel_ablation_summary.csv"):
        key = row["method"], row["condition"]
        if key not in expected or key in scores:
            raise ValueError(f"Unexpected or repeated condition result: {key}")
        value = float(row["mpjpe_window_mean"])
        if not math.isfinite(value) or value < 0 or (key[0] == BASELINE and value == 0):
            raise ValueError(f"Invalid MPJPE for {key}")
        scores[key] = value
        cohorts.add(tuple(int(row[field]) for field in ("test_sequences", "choreography_groups", "training_seeds")))
    if scores.keys() != expected or len(cohorts) != 1:
        raise ValueError("The milestone C condition grid or matched cohort is incomplete")
    condition_gains = {(method, condition): gain(scores[BASELINE, condition], score)
                       for (method, condition), score in scores.items()}

    # Average the component errors before taking a relative gain.
    endpoint_scores = {
        (method, endpoint): math.fsum(scores[method, mask] for mask in masks) / len(masks)
        for method in METHODS for endpoint, masks in ENDPOINTS.items()
    }
    endpoint_gains = {(method, ep): gain(endpoint_scores[BASELINE, ep], score)
                      for (method, ep), score in endpoint_scores.items()}
    intervals = {}
    sequences, groups, _ = cohorts.pop()
    for row in read_csv(results / "kernel_hypotheses.csv"):
        if row["hypothesis"] != "H1":
            continue
        ep = row["endpoint"]
        if (
            row["baseline"] != BASELINE or row["proposed"] != PROPOSED
            or ep not in ENDPOINTS or ep in intervals
            or (int(row["sequences"]), int(row["choreography_groups"])) != (sequences, groups)
        ):
            raise ValueError("The H1 result does not describe the plotted CT and ECB-TGL comparison")
        point = endpoint_gains[PROPOSED, ep]
        sanity_checks = {
            "baseline_mpjpe_window_mean": endpoint_scores[BASELINE, ep],
            "proposed_mpjpe_window_mean": endpoint_scores[PROPOSED, ep],
            "gain_percent": point,
        }
        if any(not math.isclose(float(row[key]), value, rel_tol=1e-12, abs_tol=1e-12)
               for key, value in sanity_checks.items()):
            raise ValueError(f"H1 and the pooled endpoint estimates differ for {ep}")
        low, high = float(row["gain_ci95_low"]), float(row["gain_ci95_high"])
        if not math.isfinite(low) or not math.isfinite(high) or not low <= point <= high:
            raise ValueError(f"Invalid H1 interval for {ep}")
        intervals[ep] = low, high
    if intervals.keys() != ENDPOINTS.keys():
        raise ValueError("H1 must include both prespecified endpoints")
    return condition_gains, endpoint_gains, intervals


def common_scale(values: list[float]) -> tuple[float, float, list[float]]:
    low = float(min(0, 2 * math.floor(min(values) / 2)))
    high = float(max(2, 2 * math.ceil(max(values) / 2)))
    return low, high, [low, (low + high) / 2, high]


def shade(value: float, low: float, high: float) -> tuple[float, ...]:
    pale = to_rgb("#f8fbfa")
    tone = to_rgb(ACCENT if value >= 0 else TEXT)
    fraction = value / (high if value >= 0 else low)
    return tuple(start + fraction * (end - start) for start, end in zip(pale, tone, strict=True))


def label_color(background: tuple[float, ...]) -> str:
    def luminance(color):
        linear = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in color]
        return math.fsum(w * c for w, c in zip((0.2126, 0.7152, 0.0722), linear, strict=True))

    mid = luminance(background)
    dark = luminance(to_rgb(TEXT))
    dark_contrast = (max(mid, dark) + 0.05) / (min(mid, dark) + 0.05)
    white_contrast = 1.05 / (mid + 0.05)
    if max(dark_contrast, white_contrast) < 4.5:
        return "#000000"
    if dark_contrast >= white_contrast:
        return TEXT
    return "#ffffff"


def paper_font() -> str:
    for family in ("Arial", "Arimo", "Liberation Sans", "DejaVu Sans"):
        try:
            findfont(FontProperties(family=family), fallback_to_default=False)
        except ValueError:
            continue
        return family
    raise RuntimeError("No suitable sans-serif font found")


def draw_figure(condition_gains: dict, endpoint_gains: dict, intervals: dict) -> plt.Figure:
    all_values = [*condition_gains.values(), *endpoint_gains.values()]
    all_values.extend(bound for interval in intervals.values() for bound in interval)
    low, high, ticks = common_scale(all_values)
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_PT / 72), facecolor="white")
    bottom, height = 0.174, 0.668
    name_ax = fig.add_axes([0.017, bottom, 0.120, height])
    mask_ax = fig.add_axes([0.138, bottom, 0.584, height])
    fig.text(0.017, 0.976, "MPJPE gain over CT (%) ↑", fontweight="bold", fontsize=8, va="top")

    rows = list(METHODS)
    top = rows.index(PROPOSED)
    for ax in (name_ax, mask_ax):
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_axis_off()
    name_ax.set_xlim(0, 1)
    mask_ax.set_xlim(-0.5, len(CONDITIONS) - 0.5)
    name_ax.text(0, -0.77, "Gap (frames)", va="center", clip_on=False)
    for y, method in enumerate(rows):
        name, color, marker = METHODS[method]
        if method in (BASELINE, PROPOSED):
            fill = ACCENT_FILL if method == PROPOSED else NEUTRAL_FILL
            name_ax.add_patch(Rectangle((0, y - 0.47), 1, 0.94, facecolor=fill, edgecolor="none"))
        name_ax.scatter(0.10, y, color=color, marker=marker, s=18 if method == PROPOSED else 14,
                        edgecolor=TEXT, linewidth=0.28)
        name_ax.text(0.22, y, name, va="center",
                     fontweight="bold" if method == PROPOSED else "normal",
                     color=ACCENT if method == PROPOSED else TEXT)
        for x, condition in enumerate(CONDITIONS):
            value = condition_gains[method, condition]
            background = to_rgb(NEUTRAL_FILL) if method == BASELINE else shade(value, low, high)
            mask_ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=background,
                                        edgecolor="#ffffff", linewidth=0.38))
            mask_ax.text(x, y, f"{value:.2f}", ha="center", va="center", color=label_color(background),
                         fontweight="bold" if method == PROPOSED else "normal")

    mask_ax.add_patch(Rectangle((-0.49, top - 0.49), len(CONDITIONS) - 0.02, 0.98,
                                fill=False, edgecolor=ACCENT, linewidth=1.0))
    for col in (2.5, 6.5, 8.5):
        mask_ax.axvline(col, color=STROKE, linewidth=0.65)
    group_labels = ((1.0, "Short single-limb"), (4.5, "L · long single-limb"), (7.5, "W · whole body"))
    for x, label in group_labels:
        mask_ax.text(x, -1.32, label, ha="center", va="center", clip_on=False)
    for x, label in enumerate((*LENGTHS, 32, 48, "Mixed")):
        mask_ax.text(x, -0.77, str(label), ha="center", va="center", clip_on=False)

    for offset, endpoint in zip((0.751, 0.875), ENDPOINTS, strict=True):
        ax = fig.add_axes([offset, bottom, 0.103, height])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        # A small margin preserves CT's marker at exactly zero.
        ax.set_xlim(low - 0.075 * (high - low), high + 0.05 * (high - low))
        ax.axhspan(top - 0.47, top + 0.47, facecolor=ACCENT_FILL, zorder=0)
        for tick in ticks:
            ax.axvline(tick, color=STROKE if tick == 0 else GRID, linewidth=0.65 if tick == 0 else 0.45, zorder=0)
        for y, method in enumerate(rows):
            _, color, marker = METHODS[method]
            value = endpoint_gains[method, endpoint]
            if method == PROPOSED:
                lo, hi = intervals[endpoint]
                ax.errorbar(value, y, xerr=((value - lo,), (hi - value,)), fmt="none",
                            ecolor=ACCENT, elinewidth=1, capsize=1.8, zorder=2)
            ax.scatter(value, y, color=color, marker=marker, s=20 if method == PROPOSED else 15,
                       edgecolor=TEXT, linewidth=0.28, zorder=3)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{tick:g}" for tick in ticks])
        ax.tick_params(axis="x", length=2, width=0.55, pad=2.4)
        ax.set_yticks([])
        ax.set_title(f"{endpoint} endpoint", pad=7.4, fontsize=8, fontweight="bold")
        for spine in ("left", "top", "right"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(STROKE)
        ax.spines["bottom"].set_linewidth(0.55)

    scale = fig.add_axes([0.139, 0.091, 0.249, 0.022])
    scale.set_xlim(low, high)
    scale.set_ylim(0, 1)
    sections = 80
    for i in range(sections):
        step = (high - low) / sections
        x = low + i * step
        scale.add_patch(Rectangle((x, 0), step, 1, facecolor=shade(x + step / 2, low, high), edgecolor="none"))
    scale.set_yticks([])
    scale.set_xticks(ticks)
    scale.set_xticklabels([f"{tick:g}" for tick in ticks])
    scale.tick_params(axis="x", length=2, width=0.55, pad=2.2)
    for side in scale.spines.values():
        side.set_color(STROKE)
        side.set_linewidth(0.45)
    fig.text(0.011, 0.101, "Mask gains (%)", va="center")
    fig.text(0.865, 0.066, "Endpoint gains (%)", ha="center", va="center")
    return fig


def require_text_inside_page(fig: plt.Figure) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in fig.findobj(Text):
        if artist.get_visible() and artist.get_text():
            box = artist.get_window_extent(renderer=renderer)
            if box.xmin < 0 or box.ymin < 0 or box.xmax > fig.bbox.width or box.ymax > fig.bbox.height:
                raise ValueError(f"Text outside the print canvas: {artist.get_text()}")


def main() -> None:
    project = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=project / "fractional_motion_repair/results/revision")
    parser.add_argument("--out-dir", type=Path, default=project / "submission_mathematics/figures")
    args = parser.parse_args()
    condition_gains, endpoint_gains, intervals = plot_values(args.results_dir)
    font = paper_font()
    plt.rcParams.update({
        "font.family": font, "font.size": 6.5, "axes.labelsize": 6.5, "axes.titlesize": 8,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "text.color": TEXT,
        "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
        "pdf.fonttype": 42, "pdf.use14corefonts": False,
    })
    fig = draw_figure(condition_gains, endpoint_gains, intervals)
    require_text_inside_page(fig)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_dir / f"{RESULT_NAME}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(args.out_dir / f"{RESULT_NAME}.png", dpi=300)
    plt.close(fig)
    print(f"{len(condition_gains)} mask gains, {len(endpoint_gains)} endpoint gains, {len(intervals)} H1 intervals")
    for endpoint, (lo, hi) in intervals.items():
        print(f"{endpoint}: {endpoint_gains[PROPOSED, endpoint]:.8f}% (unadjusted 95% interval {lo:.8f} to {hi:.8f})")
    print(f"Font: {font}")


if __name__ == "__main__":
    main()
