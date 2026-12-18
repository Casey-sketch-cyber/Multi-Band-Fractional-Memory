"""Standalone NumPy reference for monotone boundary correction (MBC).

Each array is one [frame, joint, coordinate] window. A Boolean mask is True
for visible [frame, joint] positions. Supply a complete reference only to
calibrate(). The apply() method can read a partially observed trajectory.
"""
from collections import Counter
from dataclasses import dataclass
from typing import Hashable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class Window:
    sequence: Hashable
    reference: np.ndarray
    observed: np.ndarray
    prediction: np.ndarray


def _arrays(x, m, q, training=False):
    x, m, q = np.asarray(x, dtype=float), np.asarray(m), np.asarray(q, dtype=float)
    if x.ndim != 3 or not all(x.shape) or q.shape != x.shape or m.shape != x.shape[:2]:
        raise ValueError("Expected two [T,J,p] arrays and a [T,J] mask")
    if m.dtype != np.bool_:
        raise ValueError("A Boolean mask with True at observations is required")
    if not np.isfinite(x if training else x[m]).all() or not np.isfinite(q[~m]).all():
        raise ValueError("Missing or non-finite values in required entries")
    if training and m.all():
        raise ValueError("Every calibration window must have a scored missing position")
    return x, m, q


def _runs(m):
    """For each joint return a half-open gap [a,b) and its eligible sides."""
    for joint, visible in enumerate(m.T):
        changes = np.diff(np.r_[0, ~visible, 0].astype(np.int8))
        starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
        for a, b in zip(starts, ends, strict=True):
            yield joint, a, b, a >= 2 and visible[a-2], b+1 < len(m) and visible[b+1]


def _geometry(x, m, q, eta):
    depth = np.zeros_like(m, dtype=int)
    multiplicity = np.zeros_like(m, dtype=int)
    shift = np.zeros_like(x)
    for j, a, b, left, right in _runs(m):
        n = b-a
        if a == 0 and b == len(m):
            continue
        if a:
            displacement = x[a-1, j]-x[a-2, j] if left else 0.
            u = x[a-1, j]+eta*displacement-q[a, j]
            multiplicity[a, j] += int(left)
        if b < len(m):
            displacement = x[b, j]-x[b+1, j] if right else 0.
            v = x[b, j]+eta*displacement-q[b-1, j]
            multiplicity[b-1, j] += int(right)
        offsets = np.arange(n)
        if a and b < len(m):
            depth[a:b, j] = np.minimum(offsets+1, n-offsets)
            shift[a:b, j] = (u+v)/2 if n == 1 else np.linspace(u, v, n)
        elif a:
            depth[a:b, j], shift[a:b, j] = offsets+1, u
        else:
            depth[a:b, j], shift[a:b, j] = n-offsets, v
    return depth, shift, multiplicity


@dataclass(frozen=True)
class Profile:
    """gains[0] is always zero. A missing depth beyond the list also gets zero."""
    eta: float
    gains: tuple[float, ...]

    def __post_init__(self):
        w = np.asarray(self.gains, dtype=float)
        if (not 0 <= self.eta <= 1 or w.ndim != 1 or not len(w) or w[0] != 0 or
                not np.isfinite(w).all() or w.min() < 0 or w.max() > 1 or
                (np.diff(w[1:]) > 0).any()):
            raise ValueError("Invalid velocity coefficient or gain profile")
        object.__setattr__(self, "eta", float(self.eta))
        object.__setattr__(self, "gains", tuple(w.tolist()))

    def apply(self, values, observed, prediction):
        """Return the completed sequence, leaving all inputs unchanged."""
        x, m, q = _arrays(values, observed, prediction)
        depth, shift, _ = _geometry(x, m, q, self.eta)
        w = np.r_[self.gains, 0.]
        delta = w[np.minimum(depth, len(self.gains))][..., None]*shift
        return np.where(m[..., None], x, q+delta)


def _ordered_levels(a, b, caps):
    """Stack algorithm. Stop at the first depth without quadratic information."""
    stack = []
    result = np.zeros_like(a)
    for d in range(1, len(a)):
        if a[d] <= 0:
            break
        start, aa, bb, u = d, a[d], b[d], caps[d]
        while True:
            value = min(u, max(0., bb/(2*aa)))
            if not stack or stack[-1][-1] >= value:
                stack.append((start, d, aa, bb, u, value))
                break
            start, _, prev_a, prev_b, prev_u, _ = stack.pop()
            aa, bb, u = aa+prev_a, bb+prev_b, min(u, prev_u)
    for start, end, *_, level in stack:
        result[start:end+1] = level
    return result


def calibrate(groups: Mapping[str, Sequence[Window]], weights: Mapping[str, float]) -> Profile:
    """Fit one profile from frozen predictions on complete calibration windows.

    Conditions have positive weights, normalized here to sum to one. Within
    each condition each sequence is equally weighted, each of its windows
    equally weighted, and each missing joint position in a window equally
    weighted. Junction means pool all eligible sides within a sequence.
    """
    # Materialize the window references once for the two calibration passes.
    groups = {k: tuple(v) for k, v in groups.items()}
    if not groups or set(weights) != set(groups):
        raise ValueError("Specify one weight per condition")
    pi = np.array([weights[k] for k in groups], dtype=float)
    if not np.isfinite(pi).all() or (pi <= 0).any() or not np.isfinite(pi.sum()):
        raise ValueError("Use finite positive condition weights")
    pi /= pi.sum()
    cross = square = 0.
    frames = 0
    stats = {}
    for name, windows in groups.items():
        count, sides = Counter(), Counter()
        for rec in windows:
            x, m, _ = _arrays(rec.reference, rec.observed, rec.prediction, training=True)
            frames = max(frames, len(m))
            count[rec.sequence] += 1
            for j, a, b, left, right in _runs(m):
                for live, t, sign in ((left, a-1, 1), (right, b, -1)):
                    if live:
                        diff = x[t, j]-x[t-sign, j]
                        cross += diff @ (x[t+sign, j]-x[t, j])
                        square += diff @ diff
                        sides[rec.sequence] += 1
        if not count or count.keys() != sides.keys():
            raise ValueError("Each condition needs a junction in every sequence")
        stats[name] = count, sides
    eta = float(np.clip(cross/square, 0., 1.)) if square else 0.
    # Axes are condition, position/junction, A/B, and depth.
    moments = np.zeros((len(groups), 2, 2, frames))
    for idx, (name, windows) in enumerate(groups.items()):
        count, sides = stats[name]
        n = len(count)
        for rec in windows:
            x, m, q = _arrays(rec.reference, rec.observed, rec.prediction, training=True)
            depth, shift, edge = _geometry(x, m, q, eta)
            d = depth[~m]
            e, z = x[~m]-q[~m], shift[~m]
            r, length = np.linalg.norm(e, axis=1), np.linalg.norm(z, axis=1)
            a = np.divide(length**2, 2*r, out=np.zeros_like(r), where=r>0)
            b = np.divide((e*z).sum(axis=1), r, out=-length, where=r>0)
            w = 1./(n*count[rec.sequence]*len(d))
            jw = edge[~m]/(n*sides[rec.sequence])
            for kind, scale in enumerate((w, jw)):
                np.add.at(moments[idx, kind, 0], d, scale*a)
                np.add.at(moments[idx, kind, 1], d, scale*b)
    if not np.isfinite(moments).all():
        raise ValueError("Cannot calibrate with non-finite moments")
    # Include every condition and the separate junction constraints.
    a, b = moments[:, :, 0], moments[:, :, 1]
    caps = np.divide(b, a, out=np.ones_like(a), where=a>0)
    caps[b<0] = 0.
    cap = np.clip(caps.min(axis=(0, 1)), 0., 1.)
    gain = _ordered_levels(pi @ a[:, 0], pi @ b[:, 0], cap)
    return Profile(eta, tuple(gain))


if __name__ == "__main__":
    # Two synthetic conditions, one frozen imputer and a new hidden interval.
    t = np.arange(20, dtype=float)
    truth = np.stack((t, np.sin(t/5), np.cos(t/5)), axis=-1)[:, None]
    prediction = np.stack((t-.6*np.sin(t/2), .8*np.sin(t/4), .9*np.cos(t/6)), axis=-1)[:, None]
    groups = {}
    for label, length in (("short", 4), ("long", 10)):
        mask = np.ones((20, 1), dtype=bool)
        mask[4:4+length] = False
        groups[label] = [Window(0, truth, mask, prediction)]
    fitted = calibrate(groups, {"short": 1., "long": 1.})
    observed = np.ones((20, 1), dtype=bool)
    observed[6:13] = False
    available = np.where(observed[..., None], truth, np.nan)
    result = fitted.apply(available, observed, prediction)
    np.testing.assert_array_equal(result[observed], truth[observed])
    print("Velocity multiplier", fitted.eta)
    print("Gains at depths 1 to 5", fitted.gains[1:6])
    print("First corrected coordinate vector", result[6, 0])
