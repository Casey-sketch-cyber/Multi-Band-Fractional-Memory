"""Compare the independent NumPy implementation with the research pipeline.

The generated examples exercise missing slots, one-sided gaps, singletons,
zero residuals and unequal sequence lengths. No motion data are required.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch

from numpy_mbc import Profile, Window, calibrate as fit_numpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from boundary_correction import correct
from boundary_evaluation import CONDITION_WEIGHTS, FRAMES, PRIMARY, calibrate, calibrate_velocity


class SyntheticGrid:
    calibration = True
    names = ["one", "two", "three"]
    index = np.array([0, 1, 1, 2, 2, 2])
    counts = np.array([1, 2, 3])

    def __init__(self, rng, trial):
        t = np.arange(FRAMES, dtype=float)[None, :, None, None]
        shapes = (len(self.index), 1, 4, 3)
        x = np.sin(t / rng.uniform(5, 15, shapes) + rng.normal(size=shapes))
        x += rng.normal(size=x.shape)*.02
        # Mock frozen output, reused across all six calibration conditions.
        q = x + .15*np.sin(t/rng.uniform(3, 30, shapes)+rng.normal(size=shapes))
        if trial % 3 == 0:
            q[:, 7:9, 0] = x[:, 7:9, 0]
        if trial % 4 == 0:
            x[:] = 0.
        groups = {}
        for i, name in enumerate(PRIMARY):
            group = groups[name] = []
            for k, seq in enumerate(self.index):
                m = np.ones((FRAMES, 4), dtype=bool)
                m[7:7+10+3*i, 0] = False
                m[10:11, 1] = False
                m[64:64+rng.integers(3, 30), 1] = False
                m[:4+i+k, 2] = False
                m[-2-i:, 2] = False
                if trial % 2:
                    m[:, 3] = False
                else:
                    m[rng.integers(0, FRAMES, 5), 3] = False
                group.append(Window(int(seq), x[k], m, q[k]))
        self.groups = groups
        self.prediction = torch.from_numpy(q)

    def samples(self, condition):
        group = self.groups[condition]
        x = torch.from_numpy(np.stack([w.reference for w in group]))
        m = torch.from_numpy(np.stack([w.observed for w in group]))
        yield slice(None), x, m[..., None].expand_as(x), m

    def imputer(self, values, mask, return_uncovered):
        if not return_uncovered:
            raise AssertionError("Dense output was requested incorrectly")
        return torch.where(mask, values, self.prediction), self.prediction


def verify():
    rng = np.random.default_rng(8823)
    prof = Profile(.8, (0., 1., .6, .4, .2))
    # Use an intentionally short profile on longer one-sided gaps.
    masks = np.array(list(product([False, True], repeat=9)))[:, :, None]
    x = rng.normal(size=(*masks.shape, 3))
    q = rng.normal(size=x.shape)
    y = correct(torch.from_numpy(q), torch.from_numpy(x), torch.from_numpy(masks),
                prof.eta, np.pad(prof.gains, (0, 9-len(prof.gains)))).numpy()
    test = np.stack([prof.apply(np.where(m[..., None], a, np.nan), m,
                                np.where(m[..., None], np.nan, p))
                     for a, m, p in zip(x, masks, q, strict=True)])
    np.testing.assert_array_equal(test[masks], x[masks])
    infer_err = np.abs(test-y).max()
    speed_err = gain_err = 0.
    fits, nonzero, windows = 16, 0, 0
    for trial in range(fits):
        grid = SyntheticGrid(rng, trial)
        speed, sides = calibrate_velocity(grid)
        ref = calibrate(grid, grid.imputer, speed, sides)
        portable = fit_numpy(grid.groups, CONDITION_WEIGHTS)
        restored = Profile(**json.loads(json.dumps(asdict(portable))))
        if portable != restored:
            raise AssertionError("Profile changed after serialization")
        speed_err = max(speed_err, abs(speed-portable.eta))
        gain_err = max(gain_err, float(np.abs(np.subtract(
            ref["curves"]["monotone"], portable.gains)).max()))
        nonzero += int(portable.gains[1] > 0)
        windows += sum(map(len, grid.groups.values()))
    if nonzero < 8 or not np.allclose([infer_err, speed_err, gain_err], 0., atol=1e-11, rtol=0.):
        raise AssertionError((nonzero, infer_err, speed_err, gain_err))
    # A missing label cannot be used when fitting from calibration references.
    sample = grid.groups[PRIMARY[0]][0]
    invalid = Window(1, np.where(sample.observed[..., None], sample.reference, np.nan),
                     sample.observed, sample.prediction)
    try:
        fit_numpy({"masked": [invalid]}, {"masked": 1.})
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted missing calibration targets")
    return dict(role="synthetic_portable_checks", seed=8823, fits=fits, calibration_windows=windows,
                nonzero_profiles=nonzero, inference_masks=len(masks), maximum_gain_error=gain_err,
                maximum_speed_error=float(speed_err), maximum_inference_error=float(infer_err))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    cfg = parser.parse_args()
    report = json.dumps(verify(), indent=2, allow_nan=False)
    print(report)
    if cfg.output:
        with cfg.output.open("x", encoding="utf8", newline="\n") as out:
            out.write(report+"\n")
