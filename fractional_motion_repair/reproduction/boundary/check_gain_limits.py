"""Check the gain bounds, exact support and the effect of clipping after fitting.

Run on the aggregate release or with --synthetic-only. No motion files are read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from check_run_tables import interval_solution
from numpy_mbc import _ordered_levels


TOL = 1e-11


def require(ok, message):
    if not ok:
        raise ValueError(message)


def solve(a, b, caps):
    """The standalone solver expects a zero sentinel at the start."""
    return _ordered_levels(np.r_[0., a], np.r_[0., b], np.r_[0., caps])[1:]


def check_bounds(a, b, caps, w, free):
    """Here a and b are sums across conditions, caps are unpooled by depth."""
    limit = np.minimum.accumulate(caps)
    require(np.all(a > 0) and np.all((caps >= 0) & (caps <= 1)), "Domain")
    active = limit > 0
    require(np.all(b[active] + TOL >= a[active] * limit[active]), "Inconsistent caps")
    require(np.array_equal(w > 0, active), "Support differs from first zero cap")
    clipped = np.minimum(limit, free)
    require(np.all(w + TOL >= limit / 2) and np.all(w <= clipped + TOL), "Gain bounds")
    energy = a * w**2
    guaranteed = b * w - energy

    def tail(v):
        return np.cumsum(v[::-1])[::-1]

    require(np.all(tail(guaranteed) + TOL >= tail(energy)), "Tail bound")
    require(np.all(tail(energy) + TOL >= tail(a * limit**2) / 4), "Uniform lower bound")
    # Difference of the two objective values evaluated in factored form.
    cost = np.dot(a * (clipped + w) - b, clipped - w)
    require(cost + TOL >= np.dot(a, (clipped - w)**2), "Clipped objective")
    return limit, clipped, float(cost)


def verify_example():
    a = np.ones(2)
    slopes = np.array([[.5, 0.], [.5, 3.]])
    b = slopes.mean(axis=0)
    caps = np.minimum(1., slopes.min(axis=0))
    w = solve(a, b, caps)
    free = solve(a, b, np.ones_like(a))
    limit, clipped, cost = check_bounds(a, b, caps, w, free)
    np.testing.assert_array_equal(free, [.5, .5])
    np.testing.assert_array_equal(clipped, [.5, 0.])
    np.testing.assert_array_equal(w, [.25, 0.])
    # Unit-weight vectors realize A=1 and the desired slope for every stratum.
    z = np.stack((slopes, np.sqrt(9 - slopes**2)), axis=-1)
    e = np.zeros_like(z)
    e[..., 0] = 4.5
    e[:, 0] = [.125, 0.]
    z[:, 0] = [.5, 0.]

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    np.testing.assert_allclose(norm(z)**2 / (2 * norm(e)), 1., atol=1e-15)
    np.testing.assert_allclose((z * e).sum(axis=-1) / norm(e), slopes, atol=1e-15)

    def actual(x):
        return float((norm(e - x[:, None] * z) - norm(e)).mean(axis=0).sum())

    require(actual(clipped) == 0 and actual(w) == -.125 and cost == .0625, "Two-depth example")
    np.testing.assert_array_equal(2 * w, limit)
    np.testing.assert_array_equal(solve(np.ones(1), np.array([2.]), np.ones(1)), [1.])
    return dict(free=free.tolist(), clipped=clipped.tolist(), optimal=w.tolist(),
                clipping_cost=cost, actual_clipped=actual(clipped), actual_optimal=actual(w))


def synthetic(seed=19837, trials=2048):
    rng = np.random.default_rng(seed)
    largest = 0.
    for j in range(trials):
        n = int(rng.integers(1, 22))
        m = int(rng.integers(1, 8))
        aa = rng.uniform(.05, 4., size=(m, n))
        bb = aa * rng.uniform(.005, 3., size=(m, n))
        # Mix a vanishing quadratic, a nonpositive descent and a junction cap.
        if j % 3 == 0:
            bb[0, rng.integers(n)] = -float(j % 2)
        if m > 1 and j % 5 == 0:
            aa[-1, -1] = 0.
            bb[-1, -1] = -(j % 2)
        raw = np.divide(bb, aa, out=np.ones_like(aa), where=aa > 0)
        raw[bb < 0] = 0.
        caps = np.clip(raw.min(axis=0), 0., 1.)
        if j % 7 == 0:
            caps[0] = min(caps[0], rng.uniform(.01, .9))
        for mix in (rng.dirichlet(np.ones(m)), np.full(m, 1. / m)):
            a, b = mix @ aa, mix @ bb
            w, free = solve(a, b, caps), solve(a, b, np.ones(n))
            check_bounds(a, b, caps, w, free)
            largest = max(largest, float(np.max(abs(w - interval_solution(a, b, caps)))))
    require(largest <= TOL, "Stack and interval calculations disagree")
    return dict(seed=seed, problems=trials, weight_choices=2, max_interval_gap=largest)


def released(directory):
    from verify_tables import KEY, load_tables, unique_index

    tables = load_tables(directory)
    baseline = unique_index(tables["diagnostics"].query("arm == 'monotone'"), KEY).baseline
    depth = unique_index(tables["profiles"], KEY + ["depth"])
    positive = binding = affected = different = count = supported = 0
    max_cost = max_change = 0.
    minimum = 1.
    for key, frame in depth.groupby(level=KEY):
        frame = frame.droplevel(KEY).sort_index()
        np.testing.assert_array_equal(frame.index.values, np.arange(1, 128))
        a, b, caps, w, free = frame[["quadratic", "linear", "caps", "monotone", "ordered"]].values.T
        d = int(np.cumprod(a > 0).sum())
        require(d > 0 and not np.any(w[d:]) and not np.any(free[d:]), "Unsupported depths")
        a, b, caps, w, free = (v[:d] for v in (a, b, caps, w, free))
        np.testing.assert_allclose(interval_solution(a, b, np.ones(d)), free, atol=TOL, rtol=0)
        np.testing.assert_allclose(interval_solution(a, b, caps), w, atol=TOL, rtol=0)
        limit, clipped, cost = check_bounds(a, b, caps, w, free)
        active = w > 0
        count += 1
        supported += d
        positive += int(active.sum())
        binding += int((active & (abs(limit - w) <= TOL)).sum())
        if active.any():
            minimum = min(minimum, float(np.min(w[active] / limit[active])))
        n = int((abs(w - clipped) > TOL).sum())
        different += n
        affected += int(n > 0)
        max_change = max(max_change, float(np.max(abs(w - clipped))))
        max_cost = max(max_cost, float(100 * cost / baseline.loc[key]))
    require(count == len(baseline) == 84, "Incomplete set of fits")
    return dict(profiles=count, supported=supported, positive=positive, at_limit=binding,
                min_fraction=minimum, clipping_affected_profiles=affected,
                clipping_affected_depths=different, max_gain_difference=max_change,
                max_clipping_cost_pct_baseline=max_cost, tolerance=TOL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2] / "results/revision")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"example": verify_example(), "synthetic": synthetic()}
    if not args.synthetic_only:
        result["aggregate"] = released(args.data)
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
