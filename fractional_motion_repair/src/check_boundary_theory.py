"""Independent numerical checks of the constructions in the boundary-correction article."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from boundary_correction import bounded_antitonic, norm_majorizer
from boundary_diagnostics import finite_envelope, verify_linear


def statistics(e, z, weights):
    original = np.linalg.norm(e, axis=1)
    a, b = norm_majorizer(e, z)
    return (weights @ a, weights @ b, weights @ original)


def increment(e, z, weights, w):
    return weights @ (np.linalg.norm(e - w * z, axis=1) - np.linalg.norm(e, axis=1))


def extremizer(a, b, r, w):
    if r == 0:
        assert a == 0 and b <= 0
        return np.zeros((1, 2)), np.array([[-b, 0.]]), np.array([1.])
    y = np.clip(a * w, b, np.sqrt(2 * a * r))
    e = np.array([[2 * r, 0], [0, 0.]])
    z = 2 * np.array([[y, np.sqrt(max(0, 2 * a * r - y**2))], [y - b, 0.]])
    return e, z, np.array([.5, .5])


def check_theory(seed=3395):
    rng = np.random.default_rng(seed)
    worst_moment = worst_witness = worst_envelope = worst_remainder = worst_limit = 0.
    trials = 2048
    for j in range(trials):
        n = int(rng.integers(2, 25))
        e, z = rng.normal(size=(2, n, 3))
        e[rng.random(n) < .25] = 0.
        if j % 11 == 0:
            e.fill(0.)
        elif j % 13 == 0:
            z[np.any(e != 0., axis=1)] = 0.
        elif j % 17 == 0:
            z = 2. * e
        weights = rng.dirichlet(np.ones(n)) * rng.uniform(.05, 3.)
        a, b, r = statistics(e, z, weights)
        w = (j % 3) / 2 if j % 7 == 0 else rng.random()
        delta = increment(e, z, weights, w)
        q = a * w**2 - b * w
        original = np.linalg.norm(e, axis=1)
        point = np.linalg.norm(e - w * z, axis=1) - original
        positive = original > 0
        slack = weights[positive] @ ((point[positive] ** 2) / (2 * original[positive]))
        worst_remainder = max(worst_remainder, abs(q - delta - slack))
        finite = finite_envelope(a, b, r, w)
        worst_envelope = max(worst_envelope, delta - finite, finite - q)
        if abs(q) > 1e-8:
            assert np.sign(finite) == np.sign(q)
        u, v, mass = extremizer(a, b, r, w)
        difference = np.max(np.abs(np.array(statistics(u, v, mass)) - [a, b, r]))
        worst_moment = max(worst_moment, difference)
        worst_witness = max(worst_witness, abs(increment(u, v, mass, w) - finite))
        if a > 0:
            # Stable evaluation of the single-atom construction as baseline error grows.
            large = max(b * b / (2 * a), 1e8 * (1 + abs(q)))
            value = 2 * q / (1 + np.sqrt(1 + 2 * q / large))
            worst_limit = max(worst_limit, abs(value - q) / (1 + abs(q)))

    assert max(worst_moment, worst_remainder, worst_envelope) < 1e-10
    # Nearly collinear cases close to a double root have floating-point square-root error.
    assert worst_witness < 1e-6 and worst_limit < 1e-8
    for j in range(256):
        n = int(rng.integers(2, 129))
        caps = rng.random(n)
        if j % 3 == 0:
            caps[rng.integers(n)] = 0
        verify_linear(rng.normal(size=n), caps)

    gains = bounded_antitonic(np.ones(4), np.array([1.6, .4, 1.2, .2]), np.array([.9, .3, .7, .15]))
    np.testing.assert_allclose(gains, [.8, .3, .3, .1], rtol=0, atol=1e-14)
    base = np.array([5.5, 6., 6.4, 6.6, 6., 5., 3.8, 2.5])
    corrected = base + np.r_[gains, gains[::-1]] * np.linspace(-3.5, 3.5, 8)
    np.testing.assert_allclose(corrected, [2.7, 5.25, 5.95, 6.55, 6.05, 5.45, 4.55, 5.3])
    example = np.array([2., .6, 2.])
    bounded = bounded_antitonic(np.ones(3), example, np.array([1., .6, 1.]))
    unbounded = bounded_antitonic(np.ones(3), example, np.ones(3))
    np.testing.assert_allclose(bounded, [1., .6, .6])
    np.testing.assert_allclose(unbounded, [1., .65, .65])
    np.testing.assert_allclose(abs(.18 - .6 * bounded[1]), .18)
    np.testing.assert_allclose(abs(.18 - .6 * unbounded[1]), .21)
    np.testing.assert_allclose(abs(-.18 - .6 * bounded[1]), .54)
    return dict(seed=seed, moment_trials=trials, linear_programs=256, example_gains=gains.tolist(),
                example_corrected=corrected.tolist(), max_moment_error=float(worst_moment),
                max_remainder_error=float(worst_remainder), max_order_violation=float(worst_envelope),
                max_witness_discrepancy=float(worst_witness), max_scaled_limit_error=float(worst_limit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(check_theory(), indent=2, allow_nan=False)
    print(result)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8", newline="\n")
