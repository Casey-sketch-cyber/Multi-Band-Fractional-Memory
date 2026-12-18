"""Check the sharp loss envelope with the shift distribution fixed.

All examples are synthetic. The linear programs assign conditional weights
to finite sets of errors at each shift and impose the two moments directly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


def envelope(a, b, h, w):
    if a == 0.:
        return -b*w
    v = min(w, (h+b)/(2*a))
    return v*(a*v-b)+h*(w-v)


def statistics(weight, error, shift, w):
    """Evaluate the unsquared loss directly on a vector collection."""
    r, s = np.linalg.norm(error, axis=1), np.linalg.norm(shift, axis=1)
    pos = r > 0
    a = weight[pos] @ (s[pos]**2/(2*r[pos]))
    b = weight[pos] @ ((error[pos]*shift[pos]).sum(axis=1)/r[pos]) - weight[~pos] @ s[~pos]
    inc = weight @ (np.linalg.norm(error-w*shift, axis=1)-r)
    return np.array([a, b, weight@s, inc])


def realize(weight, z, a, b, h, w, eps):
    """Split every mass at a given shift, retaining the w-independent marginal."""
    c = .5*(b+h)
    if a == 0:
        pairs = [(1., 0.)]
    elif c == 0:
        pairs = [(1., -h/(2*a))]
    elif a*w >= c:
        pairs = [(c/h, c/(2*a)), ((h-c)/h, 0.)]
    else:
        q = (a-eps)*w
        t = (h-q)/(2*eps)
        pairs = [(q/h, w/2), ((c-q)/h, t), ((h-c)/h, -t)]
    proportions = np.array([p for p, _ in pairs])
    mass = np.array([weight*p for p in proportions])
    shift = np.array([z for _ in pairs])
    error = np.array([ratio*z for _, ratio in pairs])
    if (mass < 0).any() or not np.allclose(mass.sum(axis=0), weight, atol=1e-13, rtol=1e-13):
        raise AssertionError("Shift distribution changed")
    return statistics(mass.flatten(), error.reshape(-1,z.shape[1]), shift.reshape(-1,z.shape[1]), w)


def finite_program(rng, a, b, w):
    """An independent finite-support problem. The weighted total shift length is one."""
    z = rng.normal(size=(3, 2))
    weights = rng.uniform(.2, 1.5, size=len(z))
    weights /= weights @ np.linalg.norm(z, axis=1)
    right = np.r_[weights, a, b]
    columns, gains = [], []
    # Include exact predictions. Positive radii span near and far errors.
    ratios = [0., 1/(2*a), w/2, (1+b)/(4*a), 1e4/a, *np.geomspace(.015, 100., 9)]
    for j, shift in enumerate(z):
        transverse = np.array([-shift[1], shift[0]])
        for t in ratios:
            for cosine in np.linspace(-1., 1., 7) if t > 0 else (0.,):
                e = t*(cosine*shift+np.sqrt(1-cosine**2)*transverse)
                qa, qb, _, gain = statistics(np.ones(1), e[None], shift[None], w)
                columns.append(np.r_[np.eye(len(z))[j], qa, qb])
                gains.append(gain)
    solved = linprog(-np.array(gains), A_eq=np.stack(columns, axis=1), b_eq=right, method="highs",
                     options={"primal_feasibility_tolerance":1e-9, "dual_feasibility_tolerance":1e-9})
    if not solved.success:
        raise AssertionError(solved.message)
    return -solved.fun


def verify():
    rng = np.random.default_rng(47339)
    trials, programs = 2048, 128
    largest_moment = max_upper = largest_residual = max_remainder = 0.
    count = {"quadratic":0, "linear":0, "switch":0}
    for k in range(trials):
        dim, n = (1, 2, 3, 5)[k%4], int(rng.integers(2, 16))
        z = rng.normal(size=(n,dim))
        weight = rng.uniform(.2, 2., size=n)
        weight /= weight.sum()
        e = rng.normal(size=z.shape)
        z[0] = 0.
        e[1] = 0.
        w = rng.uniform(.02, 1.8)
        qa, qb, h, delta = statistics(weight,e,z,w)
        bound = envelope(qa,qb,h,w)
        max_upper = max(max_upper, (delta-bound)/(1+h*w))
        # Vary A and B independently, including perfect alignment in either direction.
        a = h*rng.uniform(.12, 2.4)
        b = h*(-1. if k%11 == 0 else 1. if k%13 == 0 else rng.uniform(-1.,1.))
        c = (b+h)/2
        if k%9 == 0 and c>0:
            w = c/a
            count["switch"] += 1
        else:
            count["quadratic" if a*w<c else "linear"] += 1
        target = envelope(a,b,h,w)
        eps = a*1e-5
        first, second, third, actual = realize(weight,z,a,b,h,w,eps)
        scale = 1+h*w
        largest_moment = max(largest_moment, abs(first-a)/(1+a), abs(second-b)/(1+h),
                             abs(third-h)/(1+h))
        largest_residual = max(largest_residual, max(0., actual-target)/scale)
        allowance = eps*w*w if a*w<c else 0.
        max_remainder = max(max_remainder, max(0., target-actual-allowance)/scale)
        if a*w <= b:
            np.testing.assert_allclose(target, a*w*w-b*w, atol=1e-12)
    # Degenerate cases with zero curvature or no movement.
    for z in (np.zeros((2,2)), np.eye(2)):
        a, b, h, delta = statistics(np.ones(2), np.zeros_like(z), z, .37)
        np.testing.assert_allclose(envelope(a,b,h,.37), delta, atol=1e-14)
    # An indivisible entry at w=1/2 improves by 1/2, unlike the split-mass extremum.
    a,b,h,delta = statistics(np.ones(1), np.array([[.5]]), np.array([[1.]]), .5)
    np.testing.assert_allclose([delta, envelope(a,b,h,.5)], [-.5,-.25], atol=1e-14)
    worst_lp_excess, worst_lp_gap = 0., 0.
    for j in range(programs):
        a, b, w = rng.uniform(.3, 2.), rng.uniform(-1.,1.), rng.uniform(.05,1.3)
        if j%7 == 0:
            b = -1. if j%2 else 1.
        value = finite_program(rng,a,b,w)
        limit = envelope(a,b,1.,w)
        worst_lp_excess = max(worst_lp_excess, value-limit)
        worst_lp_gap = max(worst_lp_gap, limit-value)
    errors = np.array([largest_moment,max_upper,largest_residual,max_remainder,worst_lp_excess,worst_lp_gap])
    limits = np.array([1e-12,1e-12,1e-9,1e-9,1e-8,2e-4])
    if not np.isfinite(errors).all() or (errors > limits).any():
        raise AssertionError(errors)
    return dict(role="synthetic_shift_marginal", seed=47339, vector_trials=trials, cases=count,
                linear_programs=programs, max_moment_error=float(largest_moment),
                max_upper_violation=float(max_upper), max_witness_excess=float(largest_residual),
                max_witness_shortfall_beyond_allowance=float(max_remainder),
                max_lp_excess=float(worst_lp_excess), max_gap_for_finite_support=float(worst_lp_gap))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.dumps(verify(), indent=2, allow_nan=False)
    print(data)
    if args.output:
        with args.output.open("x", encoding="utf8", newline="\n") as dst:
            dst.write(data+"\n")
