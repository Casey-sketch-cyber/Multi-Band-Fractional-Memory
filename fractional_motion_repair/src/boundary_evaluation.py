"""Fit on calibration groups, then score frozen corrections on disjoint groups."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from boundary_correction import (
    boundary_samples, correction_basis, edge_multiplicity, fit_profiles, norm_majorizer,
)
from boundary_data import require
from bridge_ablation import CONDITIONS, TRAINING_SEEDS
from external_baselines import pchip_interpolate
from g4_projection import project
from pilot import linear_interpolate, make_mask
from raw_suite import RawWindowDataset
from skeleton_config import skeleton_for_joints

FRAMES = 128
BATCH = 32
PRIMARY = CONDITIONS[3:9]
GROUPS = {"L": PRIMARY[:4], "W": PRIMARY[4:]}
CONDITION_WEIGHTS = {c: 0.5 / len(group) for group in GROUPS.values() for c in group}
REGIONS = {"depth_1": (1, 1), "depth_2": (2, 2), "depth_3_4": (3, 4),
           "depth_5_8": (5, 8), "depth_9_16": (9, 16), "depth_17_plus": (17, FRAMES)}
METRICS = ("mpjpe", "junction", "velocity", "acceleration", "bone", *REGIONS)
ARMS = ("original", "observed_bridge", "full", "edge_only", "constant", "exponential",
        "independent", "ordered", "zero_speed", "monotone")


class WindowGrid:
    """Immutable window/mask streams shared by all predictors in a partition."""
    def __init__(self, cache, indices, device, *, calibration):
        self.calibration = calibration
        self.conditions = PRIMARY if calibration else CONDITIONS
        self.seeds = {c: (20281201 if calibration else 20281301) + CONDITIONS.index(c)
                      for c in self.conditions}
        data = RawWindowDataset(cache, indices, FRAMES, "fixed", TRAINING_SEEDS[0], stride=FRAMES)
        sequences, self.index, self.counts = np.unique(
            [i for i, _ in data.records], return_inverse=True, return_counts=True)
        require(np.array_equal(sequences, np.sort(indices)), "Some sequences had no windows")
        self.names = [str(data.names[i]) for i in sequences]
        self.index = self.index.reshape(-1)
        self.windows = len(data)
        self.batches = [slice(i, min(i + BATCH, self.windows)) for i in range(0, self.windows, BATCH)]
        self.target = torch.stack([data[i] for i in range(self.windows)]).to(device)
        self.joints = self.target.shape[2]
        require(torch.isfinite(self.target).all(), "Invalid reference data")
        if self.joints == 22:
            require(not self.target[:, :, 0].count_nonzero(), "Inconsistent hip origin")
        self.masks, self.hashes = {}, {}
        for condition in self.conditions:
            rng = torch.Generator().manual_seed(self.seeds[condition])
            mask = torch.cat([make_mask(s.stop - s.start, FRAMES, self.joints, condition, rng)
                              for s in self.batches])
            self.hashes[condition] = hashlib.sha256(mask.numpy().tobytes()).hexdigest()
            self.masks[condition] = mask.to(device)

    def evidence(self):
        return {"sequences": len(self.names), "windows": self.windows, "mask_seeds": self.seeds,
                "mask_sha256": self.hashes, "roster_sha256": hashlib.sha256(
                    "\n".join(self.names).encode()).hexdigest()}

    def samples(self, condition):
        for span in self.batches:
            target = self.target[span]
            mask = self.masks[condition][span]
            observed = mask[..., 0].bool()
            if self.joints == 22:
                observed[:, :, 0] = True
            yield span, target, mask, observed


def calibrate_velocity(grid):
    """Pool eligible junctions. Their total counts also define the metric weights."""
    require(grid.calibration, "Fitting requires the calibration partition")
    cross, square = 0., 0.
    counts = {}
    for condition in PRIMARY:
        counts[condition] = np.zeros(len(grid.names), dtype=np.int64)
        for span, target, _, observed in grid.samples(condition):
            v, step, ok = boundary_samples(target.double(), observed)
            cross += ((v * step).sum(-1) * ok).sum().item()
            square += (v.square().sum(-1) * ok).sum().item()
            np.add.at(counts[condition], grid.index[span], ok.sum((1, 2)).cpu().numpy())
        require((counts[condition] > 0).all(), "Missing junction support")
    return float(np.clip(cross / square, 0, 1)) if square else 0., counts


def predict(net, target, mask, observed):
    inputs = torch.where(mask.bool(), target, 0.)
    result, dense = net(inputs, mask, return_uncovered=True)
    require(torch.equal(result, torch.where(mask.bool(), inputs, dense)), "Invalid observed overwrite")
    require(torch.isfinite(dense).all(), "Nonfinite neural predictor")
    original = torch.where(observed[..., None], inputs, result)
    return inputs.double(), original.double(), dense.double()


@dataclass
class _CalibrationBatch:
    depth: np.ndarray
    residual: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    point_weight: np.ndarray
    junction_weight: np.ndarray


def calibration_batch(grid, condition, junction_counts, span, target, observed, original, inputs):
    depth, position, velocity = correction_basis(original, inputs, observed)
    edge = edge_multiplicity(observed)
    missing = ~observed
    window, frame, joint = np.nonzero(missing.cpu().numpy())
    selected = (window, frame, joint)
    sequences = grid.index[span][window]
    n = len(grid.names)
    miss_count = np.bincount(window, minlength=len(target))
    require((miss_count > 0).all(), "Window missing the intended gap")
    point_weight = 1. / (n * grid.counts[sequences] * miss_count[window])
    junction_weight = edge.cpu().numpy()[selected] / (n * junction_counts[condition][sequences])
    return _CalibrationBatch(depth.cpu().numpy()[selected], (target - original).cpu().numpy()[selected],
                             position.cpu().numpy()[selected], velocity.cpu().numpy()[selected],
                             point_weight, junction_weight)


def _sum_by_depth(batch, values):
    return np.stack([np.bincount(batch.depth, weights=values * weight, minlength=FRAMES)
                     for weight in (batch.point_weight, batch.junction_weight)])


def _fit(batches, speed):
    groups = np.zeros((len(PRIMARY), 2, 2, FRAMES), dtype=np.float64)
    for index, condition in enumerate(PRIMARY):
        for sample in batches[condition]:
            a, b = norm_majorizer(sample.residual, sample.position + speed * sample.velocity)
            groups[index, :, 0] += _sum_by_depth(sample, a)
            groups[index, :, 1] += _sum_by_depth(sample, b)
    objective = sum(CONDITION_WEIGHTS[c] * row[0] for c, row in zip(PRIMARY, groups, strict=True))
    curves = fit_profiles(objective, groups.reshape(-1, 2, FRAMES))
    return curves, objective, groups


@torch.inference_mode()
def calibrate(grid, net, speed, junction_counts):
    require(grid.calibration, "Attempted fitting on the evaluation partition")
    batches = {}
    for condition in PRIMARY:
        batches[condition] = []
        for span, target, mask, observed in grid.samples(condition):
            inputs, original, _ = predict(net, target, mask, observed)
            batches[condition].append(calibration_batch(grid, condition, junction_counts, span, target,
                                                        observed, original, inputs))
    curves, objective, groups = _fit(batches, speed)
    curves["zero_speed"] = _fit(batches, 0.)[0]["monotone"]
    w = curves["monotone"]
    # Check the *original*, unsquared Euclidean objective separately from its bound.
    changes = np.zeros((len(PRIMARY), 2, FRAMES))
    for index, condition in enumerate(PRIMARY):
        for sample in batches[condition]:
            offset = w[sample.depth, None] * (sample.position + speed * sample.velocity)
            delta = np.linalg.norm(sample.residual - offset, axis=1) - np.linalg.norm(sample.residual, axis=1)
            changes[index] += _sum_by_depth(sample, delta)
    bound = groups[:, :, 0] * w**2 - groups[:, :, 1] * w
    require(np.max(changes - bound) < 1e-11 and np.max(bound) < 1e-11, "Calibration bound failed")
    total = sum(CONDITION_WEIGHTS[c] * row[0] for c, row in zip(PRIMARY, changes, strict=True))
    lower = objective[0] * w**2
    require(np.max(np.cumsum((total + lower)[::-1])) < 1e-11, "Suffix bound failed")
    return {
        "velocity_factor": speed, "curves": {k: v.tolist() for k, v in curves.items()},
        "objective": objective.tolist(), "protected": groups.tolist(), "changes": changes.tolist(),
        "observed_reduction": float(-total.sum()), "certified_reduction": float(lower.sum()),
        "max_protected_increase": float(changes.max()),
    }


def corrected_arms(net, target, mask, observed, fit):
    inputs, original, dense = predict(net, target, mask, observed)
    depth, position, velocity = correction_basis(original, inputs, observed)
    bridge = project(dense, inputs, mask)[0]
    if target.shape[2] == 22:
        bridge[:, :, 0] = 0
    predictions = [original, bridge]
    direction = position + fit["velocity_factor"] * velocity
    for arm in ARMS[2:]:
        curve = fit["curves"][arm]
        offset = position if arm == "zero_speed" else direction
        predictions.append(original + curve[depth][..., None] * offset)
    return torch.stack(predictions), depth


def metrics(prediction, target, observed, depth):
    """Per-window numerators and denominators before sequence aggregation."""
    missing = ~observed
    edge = edge_multiplicity(observed)
    error = prediction - target
    distances = error.norm(dim=-1)
    require(not (distances * observed).count_nonzero(), "An observed point was changed")
    require(torch.isfinite(distances).all(), "Nonfinite prediction")
    point_counts = missing.sum((1, 2))
    require((point_counts > 0).all(), "Empty position support")
    numerators = [distances.sum((-2, -1)) / point_counts]
    denominators = [torch.ones_like(point_counts)]

    def add(values, weights):
        numerators.append((values * weights).sum((-2, -1)))
        denominators.append(weights.sum((1, 2)))

    add(distances, edge)
    add(error.diff(dim=2).norm(dim=-1), missing[:, :-1] | missing[:, 1:])
    add(error.diff(n=2, dim=2).norm(dim=-1), missing[:, :-2] | missing[:, 1:-1] | missing[:, 2:])
    bones = skeleton_for_joints(target.shape[2]).edges
    left, right = zip(*bones)
    reference = (target[:, :, left] - target[:, :, right]).norm(dim=-1)
    lengths = (prediction[:, :, :, left] - prediction[:, :, :, right]).norm(dim=-1)
    add((lengths - reference).abs(), missing[:, :, left] | missing[:, :, right])
    for low, high in REGIONS.values():
        add(distances, (depth >= low) & (depth <= high))
    return torch.stack(numerators, dim=-1), torch.stack(denominators, dim=-1)


@torch.inference_mode()
def score(grid, net=None, fit=None):
    require(not grid.calibration, "Use the designated evaluation set for transfer scores")
    if net is None:
        arms = ("linear", "pchip")
    else:
        arms = ARMS
        fit = {**fit, "curves": {name: torch.as_tensor(values, device=grid.target.device, dtype=torch.float64)
                                 for name, values in fit["curves"].items()}}
    for condition in CONDITIONS:
        totals = np.zeros((len(grid.names), len(arms), len(METRICS)))
        support = np.zeros((len(grid.names), len(METRICS)), dtype=np.int64)
        for span, target, mask, observed in grid.samples(condition):
            if net is None:
                inputs = torch.where(mask.bool(), target, 0.)
                linear = linear_interpolate(inputs, mask)
                cubic = pchip_interpolate(inputs, mask)
                depth, _, _ = correction_basis(linear, inputs, observed)
                predictions = torch.stack((linear, cubic)).double()
            else:
                predictions, depth = corrected_arms(net, target, mask, observed, fit)
            values, counts = metrics(predictions, target.double(), observed, depth)
            np.add.at(totals, grid.index[span], values.transpose(0, 1).cpu().numpy())
            np.add.at(support, grid.index[span], counts.cpu().numpy())
        require((support[:, :5] > 0).all() and np.array_equal(support[:, 0], grid.counts),
                "Invalid sequence support")
        yield {"condition": condition, "names": grid.names, "metrics": METRICS, "arms": arms,
               "totals": totals.tolist(), "support": support.tolist()}
