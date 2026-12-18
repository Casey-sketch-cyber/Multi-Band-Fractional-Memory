"""Figure 2. Sharp bounds for the illustrative moments A = 1 and B = 0.8."""

from pathlib import Path
import argparse

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
import numpy as np


def sharp_bound(w, r):
    # The value of y that maximizes the finite-baseline envelope.
    y = np.minimum(np.sqrt(2 * r), np.maximum(.8, w))
    root = np.sqrt(np.maximum(0., (r - w * y)**2 + w**2 * (2 * r - y**2)))
    return (y - .8) * w + root - r


def draw(directory):
    directory.mkdir(exist_ok=True, parents=True)
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 7.6,
        "axes.edgecolor": "#71808b", "axes.linewidth": .55, "text.color": "#20303d",
        "axes.labelcolor": "#20303d", "xtick.color": "#344a59", "ytick.color": "#344a59",
        "xtick.major.width": .5, "ytick.major.width": .5, "mathtext.fontset": "dejavusans",
    })
    w = np.linspace(0, 1, 1001)
    q = w**2 - .8 * w
    fig, ax = plt.subplots(figsize=(392 / 72, 185 / 72))
    fig.subplots_adjust(left=.141, right=.977, top=.86, bottom=.20)
    ax.set(xlim=(0, 1), ylim=(-.35, .227))
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvspan(0, .8, color="#edf6f4", zorder=-3)
    ax.axhline(0, color="#6a7982", lw=.7)
    ax.axvline(.8, color="#697c84", lw=.7, ls=(0, (2, 2)))
    ax.axvline(.4, color="#82979d", lw=.55, ls=(0, (2, 2)), ymin=.046, ymax=.33)
    ax.plot(w, q, color="#006864", lw=1.7, label=r"Two statistics, $Q(w)$")
    for r, color, dash in ((.50, "#465675", (4.5, 1.6)), (.32, "#ac580f", (2, 1.3))):
        y = sharp_bound(w, r)
        np.testing.assert_array_less(y, q + 1e-8)
        assert np.max(np.abs(y[[0, 800]])) < 1e-12
        ax.plot(w, y, color=color, lw=1.28, ls=(0, dash), label=rf"Known $R={r:.2f}$")
    ax.scatter([.4, .8], [-.16, 0], s=18, color="#006864", ec="white", lw=.6, zorder=5)
    ax.text(.40, .144, "All three bounds certify no increase", ha="center", color="#006864",
            fontsize=7.45, weight="bold")
    ax.annotate("Largest admissible gain", xy=(.8, 0.), xytext=(.72, .063),
                arrowprops={"arrowstyle": "-", "color": "#465675", "lw": .55, "shrinkB": 3},
                ha="right", fontsize=6.9)
    ax.annotate(r"Minimum of $Q$", xy=(.4, -.16), xytext=(.4, -.089),
                arrowprops={"arrowstyle": "-", "color": "#006864", "lw": .7, "shrinkB": 3},
                ha="center", va="bottom", color="#006864", fontsize=7.2)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.02), columnspacing=1.7, frameon=False,
              handlelength=2.3, handletextpad=.55, borderpad=0, fontsize=7.4)
    ax.set_xlabel(r"Gain $w$", labelpad=4)
    ax.set_ylabel("Worst change in error", labelpad=6)
    ax.xaxis.set_major_locator(MultipleLocator(.2))
    ax.yaxis.set_major_locator(MultipleLocator(.1))
    fmt = FuncFormatter(lambda v, p: "0" if abs(v) < 1e-10 else f"{v:.1f}".replace("-", "\N{MINUS SIGN}"))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.tick_params(length=2.6, labelsize=7)
    fig.savefig(directory / "mbc_envelope.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(directory / "mbc_envelope.png", dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    draw(parser.parse_args().output)
