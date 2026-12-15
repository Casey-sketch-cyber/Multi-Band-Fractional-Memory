"""Deterministic synthetic acceptance for the boundary correction and its solver."""

from __future__ import annotations

import itertools
import json

import numpy as np
import torch

from boundary_correction import (
    boundary_samples, bounded_antitonic, correct, edge_multiplicity, fit_profiles, norm_majorizer,
)


def enumerated_optimum(a, b, caps):
    """Independent small-instance oracle by enumeration of contiguous constant blocks."""
    optimum = np.inf
    for cuts in itertools.product((0, 1), repeat=len(a) - 1):
        end_points = [i + 1 for i, cut in enumerate(cuts) if cut] + [len(a)]
        x = np.zeros_like(a)
        start = 0
        for stop in end_points:
            interval = slice(start, stop)
            x[interval] = np.clip(b[interval].sum() / (2 * a[interval].sum()), 0, caps[interval].min())
            start = stop
        if np.all(x[:-1] >= x[1:]):
            optimum = min(optimum, (a * x**2 - b * x).sum())
    return optimum


def check_optimizer(rng):
    worst = 0.0
    for trial in range(256):
        size = trial % 8 + 1
        a = rng.uniform(0.01, 3, size)
        b = rng.normal(0.8, 2, size)
        caps = rng.uniform(0, 1, size)
        if trial % 5 == 0:
            caps[trial % size] = 0
        x = bounded_antitonic(a, b, caps)
        assert np.all((x >= 0) & (x <= caps)) and np.all(x[:-1] >= x[1:])
        optimum = enumerated_optimum(a, b, caps)
        worst = max(worst, abs((a * x**2 - b * x).sum() - optimum))
    assert worst < 1e-11
    return worst


def check_majorizer(rng):
    residual = rng.normal(size=(6, 32, 100, 3))
    residual[:, :, ::11] = 0
    direction = 0.8 * residual + rng.normal(size=residual.shape)
    direction[:, 0] = 0
    a, b = norm_majorizer(residual, direction)
    protected = np.stack((a.sum(-1), b.sum(-1)), axis=1)
    objective = protected.mean(axis=0)
    w = fit_profiles(objective, protected)["monotone"]
    assert w[1] > 0 and np.all(np.diff(w[1:]) <= 1e-12)
    changed = residual - w[None, :, None, None] * direction
    delta = np.linalg.norm(changed, axis=-1) - np.linalg.norm(residual, axis=-1)
    bound = a * w[None, :, None]**2 - b * w[None, :, None]
    assert np.max(delta - bound) < 1e-12
    assert np.max(bound.sum(axis=-1)) < 1e-12
    suffix = delta.sum(-1).mean(0) + objective[0] * w**2
    assert np.max(np.cumsum(suffix[::-1])) < 1e-12


def check_gaps():
    # Exhaust all visibility patterns, including zero, one and two available ends.
    size = 9
    observed = torch.tensor(list(itertools.product((False, True), repeat=size)))[:, :, None]
    generator = torch.Generator().manual_seed(20261215)
    shape = (*observed.shape, 3)
    values, q = [torch.randn(shape, dtype=torch.float64, generator=generator) for _ in range(2)]
    gains = torch.tensor([0.0] + [0.85**d for d in range(size - 1)], dtype=q.dtype)
    got = correct(q, values, observed, 0.7, gains)
    safe = correct(q.masked_fill(observed[..., None], float("nan")),
                   values.masked_fill(~observed[..., None], float("nan")), observed, 0.7, gains)
    assert torch.equal(got, safe)
    truth = torch.where(observed[..., None], values, q)
    for sample, mask in enumerate(observed[:, :, 0].tolist()):
        for t in range(size):
            if mask[t] or not any(mask):
                continue
            shifts = []
            distances = []
            for outward in (-1, 1):
                j = t + outward
                while 0 <= j < size and not mask[j]:
                    j += outward
                if not 0 <= j < size:
                    continue
                anchor = values[sample, j, 0]
                forecast = anchor
                if 0 <= j + outward < size and mask[j + outward]:
                    forecast = anchor + 0.7 * (anchor - values[sample, j + outward, 0])
                shifts.append(forecast - q[sample, j - outward, 0])
                distances.append(abs(j - t))
            if len(shifts) == 1:
                offset = shifts[0]
            elif sum(distances) == 2:
                offset = (shifts[0] + shifts[1]) / 2
            else:
                fraction = (distances[0] - 1) / (sum(distances) - 2)
                offset = (1 - fraction) * shifts[0] + fraction * shifts[1]
            truth[sample, t, 0] += gains[min(distances)] * offset
    torch.testing.assert_close(got, truth, rtol=0, atol=1e-13)
    # The jump-error metric at an eligible junction is the adjacent position error.
    _, _, eligible = boundary_samples(values, observed)
    multiplicity = edge_multiplicity(observed)
    errors = got - values
    jump = errors.diff(n=2, dim=1).norm(dim=-1) * eligible
    boundary = errors.norm(dim=-1) * multiplicity
    torch.testing.assert_close(jump.sum(1), boundary.sum(1))
    assert torch.equal(eligible.sum(1), multiplicity.sum(1))
    return len(observed)


if __name__ == "__main__":
    rng = np.random.default_rng(20261215)
    discrepancy = check_optimizer(rng)
    check_majorizer(rng)
    patterns = check_gaps()
    print(json.dumps({"bounded_regression_cases": 256, "max_objective_gap": discrepancy,
                      "visibility_patterns": patterns, "bound_and_suffix_checks": "passed"}))
