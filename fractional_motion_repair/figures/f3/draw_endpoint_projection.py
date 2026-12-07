"""Draw the exact two- and one-sided projection of a synthetic cubic residual."""

import argparse
from fractions import Fraction
from html import escape
from itertools import accumulate, pairwise
from pathlib import Path


WIDTH = 523.559
HEIGHT = 174
ZERO_Y = 127.0
RESIDUAL_SCALE = 46.0
INK = "#27333d"
RAW = "#6c7680"
OFFSET = "#86999d"
TEAL = "#216d72"

LEVEL = Fraction(9, 20)
DRIFT = Fraction(8, 25)
AMPLITUDE = Fraction(18, 5)

# In normalized time s in [0, 1], R(s) = LEVEL + DRIFT*s + AMPLITUDE*s*(1-s)*(1-2*s).
RESIDUAL = (LEVEL, DRIFT + AMPLITUDE, -3 * AMPLITUDE, 2 * AMPLITUDE)

CASES = (
    ("two-sided-gap", "Two-sided gap",
     r"\widetilde{R}_t=R_t-\left[\frac{b-t}{b-a}R_a+\frac{t-a}{b-a}R_b\right]", True, 6.0),
    ("one-sided-gap", "One-sided gap", r"\widetilde{R}_t=R_t-R_a", False, 267.0),
)


def evaluate(coefficients: tuple[Fraction, ...], s: Fraction) -> Fraction:
    constant, linear, quadratic, cubic = coefficients
    return constant + s * (linear + s * (quadratic + s * cubic))


def endpoint_term(coefficients: tuple[Fraction, ...], two_sided: bool) -> tuple[Fraction, ...]:
    start = evaluate(coefficients, Fraction(0))
    end = evaluate(coefficients, Fraction(1))
    return (start, end - start if two_sided else Fraction(0), Fraction(0), Fraction(0))


def project(coefficients: tuple[Fraction, ...], two_sided: bool) -> tuple[Fraction, ...]:
    return tuple(value - anchor for value, anchor in zip(coefficients, endpoint_term(coefficients, two_sided)))


def verify_projection() -> None:
    fractions = [Fraction(i, 16) for i in range(17)]
    raw = [evaluate(RESIDUAL, s) for s in fractions]
    increments = [following - previous for previous, following in pairwise(raw)]
    mean_increment = sum(increments) / len(increments)
    projected = [Fraction(0)] + list(accumulate(value - mean_increment for value in increments))
    two_sided = project(RESIDUAL, True)
    one_sided = project(RESIDUAL, False)

    assert projected == [evaluate(two_sided, s) for s in fractions]
    assert projected[0] == projected[-1] == 0
    assert [evaluate(one_sided, s) for s in fractions] == [value - raw[0] for value in raw]
    assert evaluate(one_sided, Fraction(0)) == 0
    assert evaluate(one_sided, Fraction(1)) == DRIFT and DRIFT != 0
    assert project(two_sided, True) == two_sided
    assert project(one_sided, False) == one_sided


def text(x: float, y: float, value: str, *, size: float = 6.5, anchor: str = "start",
         bold: bool = False) -> str:
    weight = ' font-weight="bold"' if bold else ""
    return (
        f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-size="{size:g}" '
        f'fill="{INK}"{weight}>{escape(value)}</text>'
    )


def formula(x: float, y: float, value: str, *, size: float = 7.5) -> str:
    return (
        f'<g data-symbol="tex" data-tex="{escape(value, quote=True)}" '
        f'data-x="{x:g}" data-y="{y:g}" data-size="{size:g}" '
        f'data-anchor="middle" data-fill="{INK}"/>'
    )


def svg_y(residual: Fraction) -> float:
    return ZERO_Y - RESIDUAL_SCALE * float(residual)


def cubic_path(coefficients: tuple[Fraction, ...], left: float, right: float) -> str:
    """Render two cubic Bézier segments using exact positions and derivatives."""
    constant, linear, quadratic, cubic = coefficients

    def derivative(s: Fraction) -> Fraction:
        return linear + s * (2 * quadratic + 3 * s * cubic)

    def point(s: Fraction, residual: Fraction) -> str:
        return f"{left + (right - left) * float(s):.3f} {svg_y(residual):.3f}"

    fragments = ["M" + point(Fraction(0), constant)]
    for start, end in ((Fraction(0), Fraction(1, 2)), (Fraction(1, 2), Fraction(1))):
        control_step = (end - start) / 3
        start_y, end_y = evaluate(coefficients, start), evaluate(coefficients, end)
        first = point(start + control_step, start_y + control_step * derivative(start))
        second = point(end - control_step, end_y - control_step * derivative(end))
        fragments.append(f"C{first} {second} {point(end, end_y)}")
    return " ".join(fragments)


def stroke(path: str, color: str, width: float, pattern: str = "") -> str:
    dash = f' stroke-dasharray="{pattern}"' if pattern else ""
    return (
        f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width:g}" '
        f'stroke-linecap="round"{dash}/>'
    )


def circle(x: float, y: float, color: str, radius: float) -> str:
    return f'<circle cx="{x:g}" cy="{y:g}" r="{radius:g}" fill="{color}"/>'


def panel(identifier: str, name: str, equation: str, two_sided: bool, x: float) -> list[str]:
    left, right = x + 29.5, x + 232.5
    center = x + 125.25
    projected = project(RESIDUAL, two_sided)
    offset = endpoint_term(RESIDUAL, two_sided)
    offset_left = svg_y(evaluate(offset, Fraction(0)))
    offset_right = svg_y(evaluate(offset, Fraction(1)))

    lines = [
        f'  <g id="n:{identifier}" data-kind="node" data-scale="data">',
        f'    <rect x="{x:g}" y="34" width="250.5" height="126" rx="3" '
        'fill="#f8faf9" stroke="#d2d9dd" stroke-width="0.60"/>',
        "    " + text(center, 48.8, name, size=8.5, anchor="middle", bold=True),
        "    " + formula(center, 63.2, equation),
        "    " + stroke(f"M{left:g} 78 V148 M{right:g} 78 V148", "#c5d0d3", 0.6),
        "    " + stroke(f"M{left - 9:g} {ZERO_Y:g} H{right + 8:g}", "#9eacb1", 0.64),
        "    " + stroke(f"M{left:g} {offset_left:.3f} L{right:g} {offset_right:.3f}", OFFSET, 1.0, "0.2 2.7"),
        "    " + stroke(cubic_path(RESIDUAL, left, right), RAW, 1.05, "3.1 2.2"),
        "    " + stroke(cubic_path(projected, left, right), TEAL, 1.45),
        "    " + circle(left, offset_left, RAW, 1.45),
        "    " + circle(left, ZERO_Y, TEAL, 2.15),
    ]
    if two_sided:
        lines.extend([
            "    " + circle(right, offset_right, RAW, 1.45),
            "    " + circle(right, ZERO_Y, TEAL, 2.15),
        ])
    lines.append("  </g>")
    return lines


def draw_figure() -> str:
    items = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}pt" height="{HEIGHT}pt" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}"',
        '     font-family="Arimo, \'Liberation Sans\', Arial, Helvetica, sans-serif" font-size="6.5"',
        '     data-spec="ecb-tgl-fig3" data-spec-version="1" fill="#27333d">',
        "  <title>Endpoint projection</title>",
        "  <desc>The residual joins zero at both observed endpoints of the bounded gap, "
        "and only at the observed endpoint of the edge gap.</desc>",
        '  <g id="legend" data-kind="legend">',
        '    <g id="legend:raw-residual" data-kind="legend-item">',
        "      " + stroke("M136 17.8 H151", RAW, 1.05, "3.1 2.2"),
        "      " + text(156, 20.0, "Raw residual"),
        "    </g>",
        '    <g id="legend:removed-term" data-kind="legend-item">',
        "      " + stroke("M223 17.8 H238", OFFSET, 1.0, "0.2 2.7"),
        "      " + text(243, 20.0, "Removed term"),
        "    </g>",
        '    <g id="legend:projected-residual" data-kind="legend-item">',
        "      " + stroke("M314 17.8 H329", TEAL, 1.45),
        "      " + text(334, 20.0, "Projected residual"),
        "    </g>",
        "  </g>",
        "  " + stroke("M8 28 H515.5", "#a5b0b5", 0.6),
    ]
    for case in CASES:
        items.extend(panel(*case))
    items.append('  <g id="a:axes" data-kind="annotation">')
    for _, _, _, bounded, x in CASES:
        left, right = x + 29.5, x + 232.5
        items.extend([
            "    " + text(left - 13.5, ZERO_Y + 2.1, "0", anchor="middle"),
            "    " + formula(left, 154.8, "a", size=7.0),
        ])
        if bounded:
            items.append("    " + formula(right, 154.8, "b", size=7.0))
        else:
            items.append("    " + text(right, 154.8, "Window edge", anchor="end"))
    items.extend([
        "    " + text(WIDTH / 2, 168.8, "Frame", anchor="middle"),
        "  </g>",
        "</svg>",
    ])
    return "\n".join(items) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("fig.svg"))
    args = parser.parse_args()
    verify_projection()
    args.out.write_text(draw_figure(), encoding="utf-8", newline="\n")
    print("Exact P2 equivalence, constrained endpoints, open window edge and idempotence verified.")
