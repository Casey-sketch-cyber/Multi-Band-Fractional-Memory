"""Joint baseline-error and shift-marginal bounds on synthetic vector collections.

These checks do not read data or change the fitted gains. The finite linear
programs vary the conditional error weights, keeping every shift mass fixed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from check_shift_law import statistics


def joint(a, b, h, r, w):
    if a == 0 or r == 0:
        return -b*w
    c = (h+b)/2
    forced = max(h-np.sqrt(2*a*r), 0.)
    if a*w < b+forced:
        rad = r*r+2*r*w*(a*w-b-forced)
        return forced*w + np.sqrt(max(rad, 0.)) - r
    if a*w <= c:
        return w*(a*w-b)
    return h*w-c*c/a


def realize(a, b, h, r, w, eps):
    """Return (fraction, length ratio, cosine) tuples to apply at every shift."""
    c = (h+b)/2
    m = min(h, np.sqrt(2*a*r))
    if c == 0:
        p, y = m, -m
    else:
        y = np.clip(a*w, 2*c-m, c)
        p = 2*c-y
    u = np.clip(y/p, -1., 1.)
    mean = r/p
    t0 = p/(2*a)
    if np.isclose(mean, t0, atol=1e-13, rtol=1e-13):
        return [(1-p/h, 0., 0.), (p/h, t0, u)]
    if a*w < 2*c-m:
        k = 2*w*(y-a*w)/r
        denom = u+np.sqrt(max(0., u*u-k))
        low, high = w/denom, w*denom/k
    else:
        low = (1-eps)*t0
        high = t0+(mean-t0)/eps
    prob = (mean-low)/(high-low)
    return [(1-p/h, 0., 0.), (p/h*(1-prob), low, u), (p/h*prob, high, u)]


def split(weight, shift, entries, w):
    perp = np.c_[-shift[:, 1], shift[:, 0]]
    e = np.array([t*(u*shift+np.sqrt(1-u*u)*perp) for _, t, u in entries])
    mass = np.outer([part for part, _, _ in entries], weight)
    if mass.min() < -1e-13 or not np.allclose(mass.sum(axis=0), weight, rtol=1e-13, atol=1e-13):
        raise AssertionError("Changed shift marginal")
    z = np.broadcast_to(shift, e.shape).reshape(-1, 2)
    a, b, h, val = statistics(mass.ravel(), e.reshape(-1, 2), z, w)
    r = (mass*np.linalg.norm(e, axis=2)).sum()
    return np.array([a, b, h, r]), val


def finite_test(rng, w):
    """LP over a finite set of radii and angles independent of the sharpness proof."""
    z = rng.normal(size=(3, 2))
    z /= np.linalg.norm(z, axis=1)[:, None]
    weights = rng.uniform(.15, 1., size=3)
    weights /= weights.sum()
    e = rng.uniform(.5, 1.8)*z + rng.normal(scale=.15, size=z.shape)
    e[rng.integers(3)] = 0.
    a, b, h, before = statistics(weights, e, z, w)
    r = weights@np.linalg.norm(e, axis=1)
    columns, costs = [], []
    for i, shift in enumerate(z):
        normal = np.array([-shift[1], shift[0]])
        candidates = [e[i], np.zeros(2)]
        for t in np.geomspace(.05, 15., 10):
            candidates.extend(t*(u*shift+np.sqrt(1-u*u)*normal) for u in np.linspace(-1., 1., 7))
        for x in candidates:
            aa, bb, _, inc = statistics(np.ones(1), x[None], shift[None], w)
            columns.append(np.r_[np.eye(3)[i], aa, bb, np.linalg.norm(x)])
            costs.append(inc)
    optimum = linprog(-np.array(costs), A_eq=np.array(columns).T, b_eq=np.r_[weights, a, b, r],
                      method="highs", options={"primal_feasibility_tolerance":1e-9,
                                               "dual_feasibility_tolerance":1e-9})
    if not optimum.success or -optimum.fun < before-1e-8:
        raise AssertionError(optimum.message)
    return -optimum.fun-joint(a, b, h, r, w)


def verify():
    rng = np.random.default_rng(228079)
    n, nlp = 2048, 128
    eps = 1e-7
    max_moment = max_upper = max_short = max_root = 0.
    regions = dict(radical=0, quadratic=0, linear=0)
    enlarged = 0
    for i in range(n):
        z = rng.normal(size=(6, 2))
        z[0] = 0.
        weights = rng.uniform(.1, 1., size=6)
        weights /= weights.sum()
        e = rng.normal(size=z.shape)
        e[1:1+i%5] = 0.
        w = rng.uniform(.04, 2.)
        a, b, h, val = statistics(weights, e, z, w)
        r = weights@np.linalg.norm(e, axis=1)
        max_upper = max(max_upper, (val-joint(a, b, h, r, w))/(1+h*w))
        # Independently draw feasible summaries, including all regime boundaries.
        a = rng.uniform(.3, 2.)*h
        b = h*({0:-1., 1:1., 2:0.}.get(i%13, rng.uniform(-.9, 1.)))
        c = (h+b)/2
        s = c if i%7 == 0 and c>0 else rng.uniform(max(c, h*.1), 1.65*h)
        r = s*s/(2*a)
        lower = 2*c-min(h, s)
        if i%11 == 0 and c > 0:
            w = c/a
        if i%17 == 0 and lower > 0:
            w = lower/a
        target = joint(a, b, h, r, w)
        region = "radical" if a*w < lower else "quadratic" if a*w <= c else "linear"
        regions[region] += 1
        moments, actual = split(weights, z, realize(a, b, h, r, w, eps), w)
        ref = np.array([a, b, h, r])
        max_moment = max(max_moment, np.max(np.abs(moments-ref)/(1+np.abs(ref))))
        max_upper = max(max_upper, (actual-target)/(1+h*w))
        max_short = max(max_short, (target-actual)/(1+h*w))
        if b > 0:
            t = max(h-s, 0.)
            root = b/(a-t*t/(2*r))
            max_root = max(max_root, abs(joint(a, b, h, r, root))/(1+h*root))
            if not joint(a, b, h, r, .99*root) < 0 < joint(a, b, h, r, 1.01*root):
                raise AssertionError("Incorrect zero crossing")
            if s < h:
                enlarged += 1
                if root <= b/a:
                    raise AssertionError("Missing enlargement")
    # The worked example, the zero-slope plateau, and the zero-curvature case.
    np.testing.assert_allclose([joint(1., .5, 1., 9/32, w) for w in (.5, 9/16)], [-1/16, 0])
    np.testing.assert_allclose([joint(1., 0., 1., 1/8, w) for w in (.2, .25, .4)], [0, 0, .15],
                               atol=1e-14)
    np.testing.assert_allclose(joint(0., -.7, .7, 0., .3), .21)
    maximum_lp = max(0., max(finite_test(rng, rng.uniform(.1, 1.5)) for _ in range(nlp)))
    errors = np.array([max_moment, max_upper, max_short, max_root, maximum_lp])
    if not np.isfinite(errors).all() or (errors > np.array([1e-10, 1e-9, 5*eps, 1e-10, 1e-8])).any():
        raise AssertionError(errors)
    return dict(role="synthetic_joint_information", seed=228079, vector_trials=n,
                active_branches=regions, enlarged_positive_roots=enlarged, linear_programs=nlp,
                max_scaled_moment_error=float(max_moment), max_scaled_upper_violation=float(max_upper),
                max_scaled_witness_shortfall=float(max_short), witness_epsilon=eps,
                max_scaled_root_error=float(max_root), max_lp_excess=float(maximum_lp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    report = json.dumps(verify(), indent=2, allow_nan=False)
    print(report)
    if opts.output:
        with opts.output.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(report+"\n")
