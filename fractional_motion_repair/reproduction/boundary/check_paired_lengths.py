"""Sharp envelope when both arrays of lengths are retained, with numerical checks.

Only NumPy is needed. This optional refinement of the information model is
independent of all fitted motion profiles and does not alter the experiment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def clipped_levels(mass, lower, upper, total):
    """Maximize mass @ sqrt(x) with boxed x and mass @ x == total.

    Scan the breakpoints of h -> mass @ clip(h, lower, upper). Returns
    the unique maximizing array. All entries of mass must be positive.
    """
    if not (np.all(mass > 0) and np.all(upper >= lower) and np.all(lower >= 0)):
        raise ValueError("Invalid mass or bounds")
    least, most = mass @ lower, mass @ upper
    tol = 1e-12 * max(1., abs(total), most)
    if total < least-tol or total > most+tol:
        raise ValueError("Infeasible weighted sum")
    if total <= least:
        return lower.copy()
    if total >= most:
        return upper.copy()
    slope, level, height = 0., least, 0.
    changes = sorted(zip(np.r_[lower, upper], np.r_[mass, -mass]))
    for h, change in changes:
        next_level = level + (h-height)*slope
        if slope > 0 and total <= next_level:
            return np.clip(height + (total-level)/slope, lower, upper)
        level, height = next_level, h
        slope += change
    if abs(total-level) <= tol:
        return upper.copy()
    raise ArithmeticError("Breakpoint scan lost precision")


def envelope(alpha, r, s, b, w):
    """Return the maximal weighted increment and an attaining cosine per pair.

    r is the array of error lengths, s the array of shift lengths and b the
    first-order decrease including the cost of correcting exact predictions.
    A cosine of zero is returned where the angle is undefined.
    """
    alpha, r, s = (np.asarray(a, dtype=float) for a in (alpha, r, s))
    if any(a.ndim != 1 or a.shape != r.shape or not np.all(np.isfinite(a)) or np.any(a < 0)
           for a in (alpha, r, s)) or w < 0 or not np.isfinite(w) or not np.isfinite(b):
        raise ValueError("Incompatible inputs")
    active = (alpha > 0) & (r > 0)
    c = alpha[~active] @ s[~active]
    directional = alpha[active] @ s[active]
    if abs(b+c) > directional + 1e-12*max(1., directional):
        raise ValueError("Inconsistent descent coefficient")
    cosines = np.zeros_like(r)
    if w == 0 or directional == 0:
        if directional > 0:
            cosines[active & (s > 0)] = (b+c)/directional
        return w*c, cosines
    mass = alpha[active]*r[active]
    t = w*s[active]/r[active]
    target = mass @ (1+t*t) - 2*w*(b+c)
    x = clipped_levels(mass, (1-t)**2, (1+t)**2, target)
    cosine = np.divide(1+t*t-x, 2*t, out=np.zeros_like(t), where=t > 0)
    cosines[active] = np.clip(cosine, -1, 1)
    return float(w*c + mass @ (np.sqrt(x)-1)), cosines


def verify(trials=512):
    rng = np.random.default_rng(104711)
    max_stat = max_value = max_violation = 0.
    retained = extended = 0
    for j in range(trials):
        n = int(rng.integers(2, 14))
        weight = rng.uniform(.1, 1., size=n)
        weight /= weight.sum()
        r = rng.uniform(.15, 2., size=n)
        s = rng.uniform(.1, 4., size=n)
        if j % 3 == 0:
            r[0] = 0
        if j % 4 == 0:
            s[-1] = 0
        if j % 7 == 0:
            weight[-1] = 0
        orient = rng.uniform(-1, 1, size=n) if j % 2 else rng.uniform(0, 1, size=n)
        orient[r == 0] = -1.
        b = weight @ (orient*s)
        a = weight @ np.divide(s*s, 2*r, out=np.zeros_like(s), where=r > 0)
        w = rng.uniform(.01, 1.)
        value, cos = envelope(weight, r, s, b, w)
        z = np.stack([cos*s, np.sqrt(np.maximum(0., 1.-cos*cos))*s], axis=1)
        e = np.stack([r, np.zeros_like(r)], axis=1)
        with_zero = np.where(r > 0, z[:, 0], -s)
        max_stat = max(max_stat, abs(weight @ with_zero - b))
        actual = weight @ (np.linalg.norm(e-w*z, axis=1)-r)
        max_value = max(max_value, abs(value-actual))
        # Direct feasibility and global optimality via all pairwise exchanges.
        live = (weight > 0) & (r > 0)
        t = w*s[live]/r[live]
        levels = 1+t*t-2*t*cos[live]
        can_gain = levels < (1+t)**2 - 1e-10
        can_give = levels > (1-t)**2 + 1e-10
        if can_gain.any() and can_give.any():
            max_violation = max(max_violation, levels[can_give].max()-levels[can_gain].min())
        base = weight @ (np.sqrt((r-w*s*orient)**2+(w*s)**2*(1-orient**2))-r)
        max_violation = max(max_violation, base-value, value - (a*w*w-b*w))
        if 0 < b < a:
            w0 = b/a
            at_cap = envelope(weight, r, s, b, w0)[0]
            if np.all(w0*s[weight > 0] <= 2*r[weight > 0]):
                retained += 1
                max_violation = max(max_violation, abs(at_cap))
                if envelope(weight, r, s, b, (1+w0)/2)[0] <= 0:
                    raise AssertionError("Cap should be sharp")
            else:
                extended += 1
                if at_cap >= 0:
                    raise AssertionError("Envelope must be negative at the old cap")
    if max(max_stat, max_value, max_violation) > 1e-9 or min(retained, extended) == 0:
        raise AssertionError((max_stat, max_value, max_violation, retained, extended))
    for w in (0., .25, .5, .8, 1.):
        val, _ = envelope([1, 1], [1, 1], [1, 3], 4., w)
        if abs(val-(abs(1-w)+abs(1-3*w)-2)) > 1e-7:
            raise AssertionError("Two-length example")
        if envelope([1], [0], [2], -2., w)[0] != 2*w:
            raise AssertionError("All exact")
    return {"role": "synthetic_paired_length_checks", "seed": 104711, "trials": trials,
            "unchanged_interior_caps": retained, "enlarged_interior_caps": extended,
            "largest_descent_discrepancy": float(max_stat),
            "largest_increment_discrepancy": float(max_value),
            "largest_inequality_violation": float(max_violation)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    report = json.dumps(verify(), indent=2, allow_nan=False)
    print(report)
    if options.output:
        options.output.write_text(report+"\n", encoding="utf8", newline="\n")
