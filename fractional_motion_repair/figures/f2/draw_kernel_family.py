"""Draw the finite tempered GL cases from Proposition P1 without data inputs."""

import argparse
from html import escape
from math import exp, fsum, isclose, lgamma
from pathlib import Path


WIDTH = 523.559
HEIGHT = 162
TAPS = 12
FRACTIONAL_ORDER = 0.65
TEMPERING = 0.38

CASES = (
    ("tempered-gl", "Tempered GL", r"0<\beta<1,\ \lambda>0",
     FRACTIONAL_ORDER, TEMPERING, "#216d72", "filled-dot"),
    ("gl-power-law", "GL power law", r"0<\beta<1,\ \lambda=0",
     FRACTIONAL_ORDER, 0.0, "#538487", "diamond"),
    ("exponential", "Exponential", r"\beta=1,\ \lambda>0",
     1.0, TEMPERING, "#47777e", "square"),
    ("uniform-window", "Uniform window", r"\beta=1,\ \lambda=0",
     1.0, 0.0, "#659295", "bar"),
    ("instantaneous-limit", "Instantaneous limit", r"\beta\to0^+\quad(\lambda\ \mathrm{fixed})",
     0.0, TEMPERING, "#6c7680", "filled-dot"),
)


def normalized_weights(beta: float, tempering: float) -> list[float]:
    """Compute the finite unit-mass GL weights, including the one-hot limit."""
    if beta == 0:
        return [1.0] + [0.0] * (TAPS - 1)
    coefficients = [1.0]
    for lag in range(1, TAPS):
        coefficients.append(coefficients[-1] * (beta + lag - 1) / lag)
    raw = [value * exp(-tempering * lag) for lag, value in enumerate(coefficients)]
    total = fsum(raw)
    return [value / total for value in raw]


def verify_weights() -> None:
    for _, _, _, beta, tempering, _, _ in CASES:
        weights = normalized_weights(beta, tempering)
        assert isclose(fsum(weights), 1.0, abs_tol=1e-14)
        assert all(1 >= left >= right >= 0 for left, right in zip(weights, weights[1:]))
        if beta == 0:
            assert weights == [1.0] + [0.0] * (TAPS - 1)
            continue
        gamma_weights = [
            exp(lgamma(lag + beta) - lgamma(beta) - lgamma(lag + 1) - tempering * lag)
            for lag in range(TAPS)
        ]
        gamma_sum = fsum(gamma_weights)
        assert all(isclose(a, b / gamma_sum, rel_tol=1e-12) for a, b in zip(weights, gamma_weights))
        if tempering == 0:
            average_lag = fsum(lag * weight for lag, weight in enumerate(weights))
            assert isclose(average_lag, beta * (TAPS - 1) / (beta + 1), rel_tol=1e-12)
    uniform = normalized_weights(1.0, 0.0)
    exponential = normalized_weights(1.0, TEMPERING)
    assert all(isclose(value, 1 / TAPS) for value in uniform)
    assert all(isclose(right / left, exp(-TEMPERING)) for left, right in zip(exponential, exponential[1:]))


def text(x: float, y: float, value: str, *, size: float = 6.5,
         anchor: str = "start", bold: bool = False, color: str = "#27333d") -> str:
    weight = ' font-weight="bold"' if bold else ""
    return (
        f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-size="{size:g}" '
        f'fill="{color}"{weight}>{escape(value)}</text>'
    )


def formula(x: float, y: float, value: str, *, size: float = 7.5, anchor: str = "middle") -> str:
    return (
        f'<g data-symbol="tex" data-tex="{escape(value, quote=True)}" '
        f'data-x="{x:g}" data-y="{y:g}" data-size="{size:g}" '
        f'data-anchor="{anchor}" data-fill="#27333d"/>'
    )


def draw_taps(x: float, beta: float, tempering: float, color: str, marker: str) -> list[str]:
    left, right = x + 19, x + 82
    top, bottom = 83.5, 126.0
    weights = normalized_weights(beta, tempering)
    strokes = []
    markers = []
    for index, weight in enumerate(weights):
        lag_x = left + (right - left) * index / (TAPS - 1)
        tip = bottom - (bottom - top) * weight / weights[0]
        if weight:
            strokes.append(f"M{lag_x:.3f} {bottom:.3f} V{tip:.3f}")
        if marker == "diamond":
            markers.append(
                f'<path d="M{lag_x:.3f} {tip - 1.65:.3f} L{lag_x + 1.65:.3f} {tip:.3f} '
                f'L{lag_x:.3f} {tip + 1.65:.3f} L{lag_x - 1.65:.3f} {tip:.3f} Z" '
                f'fill="#ffffff" stroke="{color}" stroke-width="0.75"/>'
            )
        elif marker == "square":
            markers.append(
                f'<rect x="{lag_x - 1.30:.3f}" y="{tip - 1.30:.3f}" width="2.6" height="2.6" '
                f'fill="#ffffff" stroke="{color}" stroke-width="0.72"/>'
            )
        elif marker == "filled-dot":
            radius = 1.30 if weight else 0.70
            markers.append(f'<circle cx="{lag_x:.3f}" cy="{tip:.3f}" r="{radius:g}" fill="{color}"/>')
    stem_width = 1.65 if marker == "bar" else 0.85
    return [
        f'<path d="M{left - 3:g} {top:g} H{right + 3:g} M{left - 3:g} 104.75 H{right + 3:g}" '
        'fill="none" stroke="#c5d2d5" stroke-width="0.48"/>',
        f'<path d="M{left - 3:g} {top:g} V{bottom:g} H{right + 3:g}" '
        'fill="none" stroke="#829097" stroke-width="0.57"/>',
        f'<path d="{" ".join(strokes)}" fill="none" stroke="{color}" stroke-width="{stem_width:g}"/>',
        *markers,
    ]


def draw_figure() -> str:
    items = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}pt" height="{HEIGHT}pt" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}"',
        '     font-family="Arimo, \'Liberation Sans\', Arial, Helvetica, sans-serif" font-size="6.5"',
        '     data-spec="ecb-tgl-fig2" data-spec-version="1" fill="#27333d">',
        "  <title>Finite tempered GL kernel family</title>",
        "  <desc>Five analytic, discrete tap profiles on one peak-relative scale.</desc>",
        '  <g id="a:family-relation" data-kind="annotation">',
        "    " + text(8, 20.5, "Finite tempered GL family", size=9.5, bold=True),
        "    " + formula(516, 20.5, r"w_k/w_0=a_k(\beta)e^{-\lambda k}", size=9.5, anchor="end"),
        '    <path d="M8 29 H515.5" fill="none" stroke="#a5b0b5" stroke-width="0.60"/>',
        "  </g>",
    ]
    left_positions = (5.5, 109.5, 213.5, 317.5, 421.5)
    for x, (identifier, label, condition, beta, tempering, color, marker) in zip(left_positions, CASES):
        highlight = identifier == "tempered-gl"
        fill = "#e3f0ee" if highlight else "#f7f9f9"
        outline = "#7daaa8" if highlight else "#d2d9dd"
        label_color = "#134e53" if highlight else "#27333d"
        items.extend([
            f'  <g id="n:{identifier}" data-kind="node" data-scale="data">',
            f'    <rect x="{x:g}" y="37" width="96.5" height="108" rx="3" '
            f'fill="{fill}" stroke="{outline}" stroke-width="0.60"/>',
            "    " + text(x + 48.25, 52.2, label, size=8, anchor="middle", bold=True, color=label_color),
            "    " + formula(x + 48.25, 67.0, condition),
            *("    " + shape for shape in draw_taps(x, beta, tempering, color, marker)),
            "  </g>",
        ])
    items.append('  <g id="a:axis-labels" data-kind="annotation">')
    for x in left_positions:
        items.append("    " + text(x + 19, 137.9, "0", anchor="middle"))
        items.append("    " + text(x + 82, 137.9, "K − 1", anchor="middle"))
    items.extend([
        "    " + text(16.4, 85.6, "1", anchor="middle"),
        "    " + text(16.4, 128.15, "0", anchor="middle"),
        "    " + text(WIDTH / 2, 157.4, "Tap lag (frames)", anchor="middle"),
        "  </g>",
        "</svg>",
    ])
    return "\n".join(items) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("fig.svg"))
    args = parser.parse_args()
    verify_weights()
    args.out.write_text(draw_figure(), encoding="utf-8", newline="\n")
    print("P1 recurrence, normalized profiles and special cases verified.")
