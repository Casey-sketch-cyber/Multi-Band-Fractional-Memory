"""Independent checks of window weights, position, temporal and skeletal scores.

Generated motions only. All reference metrics below use NumPy and the declared
skeleton topology. No predictor or data archive is loaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from boundary_correction import correct, correction_basis
from boundary_evaluation import METRICS, calibration_batch, metrics
from skeleton_config import skeleton_for_joints


def norm(v):
    return np.linalg.norm(v, axis=-1)


def direct(reference, prediction, visible):
    frames, joints = visible.shape
    err = prediction-reference
    values = {k: [] for k in METRICS}
    d = np.zeros_like(visible, dtype=int)
    multiplicity = np.zeros_like(d)
    missing = ~visible
    values["mpjpe"] = [norm(err[missing]).mean()]
    for j in range(joints):
        anchors = np.flatnonzero(visible[:, j])
        if anchors.size == 0:
            continue
        for t in np.flatnonzero(missing[:, j]):
            d[t, j] = min(abs(anchors-t))
            lo = d[t, j]
            label = ("1" if lo == 1 else "2" if lo == 2 else "3_4" if lo <= 4 else
                     "5_8" if lo <= 8 else "9_16" if lo <= 16 else "17_plus")
            values["depth_"+label].append(norm(err[t, j]))
        for t in anchors:
            if t == 0 or t == frames-1 or missing[t-1, j] == missing[t+1, j]:
                continue
            # Compute the actual difference of velocity changes at the observed point.
            def jump(x):
                return (x[t+1, j]-x[t, j])-(x[t, j]-x[t-1, j])
            values["junction"].append(norm(jump(prediction)-jump(reference)))
            multiplicity[t-1 if missing[t-1, j] else t+1, j] += 1
    for name, order in (("velocity", 1), ("acceleration", 2)):
        use = np.lib.stride_tricks.sliding_window_view(missing, order+1, axis=0).any(axis=-1)
        values[name] = norm(np.diff(prediction, n=order, axis=0) -
                            np.diff(reference, n=order, axis=0))[use]
    for p, q in skeleton_for_joints(joints).edges:
        use = missing[:, p] | missing[:, q]
        a = norm(reference[use, p]-reference[use, q])
        b = norm(prediction[use, p]-prediction[use, q])
        values["bone"].extend(np.abs(a-b))
    return (np.array([np.sum(values[k]) for k in METRICS]),
            np.array([len(values[k]) for k in METRICS]), d, multiplicity)


def verify():
    rng = np.random.default_rng(13767)
    worst = weight_error = rigid_error = 0.
    windows = doubled = 0
    for joints in (17, 22):
        shape = (6, 128, joints, 3)
        x = rng.standard_normal(shape)
        visible = np.ones(shape[:-1], dtype=bool)
        visible[0, 5:101, 2:7] = False
        visible[1, :48, :] = False
        visible[2, -60:, 1:10] = False
        visible[3, 25:57, :] = False
        visible[4, 11, 1:] = False
        visible[4, :, 1] = False
        visible[5] = rng.random((128, joints)) > .35
        if joints == 22:
            x[:, :, 0] = 0.
            visible[:, :, 0] = True
        q = np.where(visible[..., None], x, rng.normal(size=shape))
        xi, qi, ob = map(torch.from_numpy, (x, q, visible))
        depth = correction_basis(qi, xi, ob)[0]
        curve = np.r_[0., np.exp(-np.arange(127)/12.)]
        adjusted = correct(qi, xi, ob, .8, curve)
        # Include a reflection and a translation. The correction reads only its permitted slots.
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rotation[:, 0] *= -1
        shift = rng.normal(size=3)
        x2 = torch.from_numpy(x @ rotation+shift)
        q2 = torch.from_numpy(q @ rotation+shift)
        q2[ob] = float("nan")
        x2[~ob] = float("nan")
        transformed = correct(q2, x2, ob, .8, curve)
        diff = abs(transformed.numpy()-(adjusted.numpy() @ rotation+shift))
        if not np.all(np.isfinite(diff)):
            raise AssertionError("Read an excluded value")
        rigid_error = max(rigid_error, diff.max())
        preds = torch.stack([qi, adjusted])
        sums, counts = metrics(preds, xi, ob, depth)
        multiplicities = []
        for i, mask in enumerate(visible):
            for arm in range(2):
                val, div, distance, edges = direct(x[i], preds[arm, i].numpy(), mask)
                np.testing.assert_array_equal(div, counts[i].numpy())
                np.testing.assert_array_equal(distance, depth[i].numpy())
                e = abs(val-sums[arm, i].numpy())/np.maximum(1., abs(val))
                np.testing.assert_allclose(val, sums[arm, i].numpy(), atol=1e-11, rtol=1e-11)
                worst = max(worst, e.max())
            multiplicities.append(edges)
            doubled += (edges == 2).sum()
            windows += 1
        # Unbalanced counts test that each represented sequence has equal total mass.
        class Grid:
            names = ("one", "two", "three")
            index = np.array([0, 1, 1, 2, 2, 2])
            counts = np.array([1, 2, 3])
        edge_counts = np.bincount(Grid.index, np.sum(multiplicities, axis=(1, 2)))
        batch = calibration_batch(Grid(), "test", {"test": edge_counts}, slice(6), xi, ob, qi, xi)
        sample_index, _, _ = np.nonzero(~visible)
        for weights in (batch.point_weight, batch.junction_weight):
            masses = np.bincount(Grid.index[sample_index], weights)
            weight_error = max(weight_error, np.max(np.abs(masses-1/3)))
        expected = (np.stack(multiplicities)[~visible] /
                    (3*edge_counts[Grid.index[sample_index]]))
        np.testing.assert_allclose(batch.junction_weight, expected, rtol=0, atol=1e-15)
        window_mass = np.bincount(sample_index, batch.point_weight)
        np.testing.assert_allclose(window_mass, 1/(3*Grid.counts[Grid.index]), rtol=0, atol=1e-13)
    if not np.all(np.isfinite([worst, weight_error, rigid_error])) or \
            max(worst, weight_error, rigid_error) > 1e-11 or doubled == 0:
        raise AssertionError((worst, weight_error, rigid_error, doubled))
    return {"role": "synthetic_metric_checks", "seed": 13767, "windows": windows,
            "scalar_comparisons": windows*2*len(METRICS), "twice_counted_endpoints": int(doubled),
            "max_scaled_sum_difference": float(worst), "max_sequence_mass_error": float(weight_error),
            "max_rigid_transform_discrepancy": float(rigid_error)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    report = json.dumps(verify(), indent=2, allow_nan=False)
    print(report)
    if options.output:
        options.output.write_text(report+"\n", encoding="utf8", newline="\n")
