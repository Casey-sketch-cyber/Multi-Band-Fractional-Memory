"""Verify the fixed-field constructions in the corollary using direct Euclidean losses.

This check has no data dependencies. Run with a Python environment containing NumPy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def length(a):
    return np.linalg.norm(a, axis=-1)


def unit(x):
    s = length(x)[:, None]
    return np.divide(x, s, out=np.zeros_like(x), where=s > 0)


def perpendicular(x):
    # Subtract the component along x from the least aligned coordinate.
    u = unit(x)
    y = np.eye(x.shape[1])[np.argmin(np.abs(u), axis=1)]
    return unit(y - np.sum(u*y, axis=1)[:, None]*u)


def stats(weights, e, z):
    r, d = length(e), length(z)
    b = np.where(r > 0, np.sum(unit(e)*z, axis=1), -d)
    a = np.divide(d*d, 2*r, out=np.zeros_like(r), where=r > 0)
    return weights @ a, weights @ b, weights @ r


def verify(trials=2048):
    rng = np.random.default_rng(20261216)
    worst_stat = worst_norm = worst_cap = 0.
    nontrivial_caps = zero_b = 0
    for case in range(trials):
        shape = (int(rng.integers(2, 25)), int(rng.integers(2, 10)))
        weights = rng.uniform(.1, 2., shape[0])
        weights[1] = 0.
        weights *= rng.uniform(.2, 5.)/weights.sum()
        x, z = rng.normal(size=shape), rng.normal(size=shape)
        x[2::5] = 0.
        z[3::4] = 0.
        # Specify A and feasible nonnegative B directly for the chosen field.
        a = 10**rng.uniform(-1., 1.)
        fixed_errors = case % 2 == 0
        upper = np.sqrt(2*a*(weights @ length(x))) if fixed_errors else weights @ length(z)
        b = (0. if case % 17 in (0, 1) else 1. if case % 17 in (2, 3) else rng.random()) * upper
        if b == 0:
            zero_b += 1
        caps = min(1., b/a)
        nontrivial_caps += int(0 < caps < 1)
        if fixed_errors:
            r = weights @ length(x)
            z = (b*x + np.sqrt(max(0., 2*a*r-b*b))*length(x)[:, None]*perpendicular(x))/r
        else:
            h = weights @ length(z)
            r = h*h/(2*a)
            c = b/h
            x = (h/(2*a))*length(z)[:, None]*(c*unit(z) + np.sqrt(max(0., 1.-c*c))*perpendicular(z))
        actual = np.asarray(stats(weights, x, z))
        error = np.max(np.abs(actual-[a,b,r])/np.maximum(1., np.abs([a,b,r])))
        worst_stat = max(worst_stat, float(error))
        w = np.r_[np.linspace(0., 1., 17), caps, caps*.8, (caps+1)/2]
        delta = length(x[None] - w[:, None, None]*z[None]) @ weights - r
        # Use a sum of squared components to avoid cancellation at collinear pairs.
        y = np.sqrt(2*a*r)
        exact = np.hypot(r - w*b, w*y*np.sqrt(max(0., 1.-(b/y)**2))) - r
        if abs(b-y) < 2e-14*max(1., y):
            exact = np.abs(r-w*b)-r
        worst_norm = max(worst_norm, float(np.max(np.abs(delta-exact))/max(1., r)))
        worst_cap = max(worst_cap, float(max(delta[w <= caps])/max(1., r)))
        if caps < 1 and delta[-1] <= 0.:
            raise AssertionError("Constructed loss should increase above the cap")
    if max(worst_stat, worst_norm, worst_cap) > 1e-10:
        raise AssertionError((worst_stat, worst_norm, worst_cap))
    w = np.linspace(0, 1, 1001)
    delta = np.abs(1-w) + np.abs(1-3*w) - 2
    if delta.max() > 1e-12 or delta[-1] != 0 or not np.isclose(delta[800], -.4):
        raise AssertionError("Counterexample fails")
    return {"role": "synthetic_fixed_field_checks", "seed": 20261216, "trials": trials,
            "fixed_errors": (trials+1)//2, "fixed_shifts": trials//2,
            "interior_caps": nontrivial_caps, "zero_initial_slope": zero_b,
            "max_scaled_statistic_error": worst_stat, "max_scaled_increment_error": worst_norm,
            "max_scaled_cap_violation": worst_cap, "counterexample_caps": [.8, 1.]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    report = json.dumps(verify(), indent=2, allow_nan=False)
    print(report)
    if options.output:
        options.output.write_text(report+"\n", encoding="utf8", newline="\n")
