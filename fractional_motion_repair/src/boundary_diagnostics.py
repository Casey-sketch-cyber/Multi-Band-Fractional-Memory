"""Calibration-only verification of moment bounds and the cost of robust optimization."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog

from boundary_correction import norm_majorizer
from boundary_data import (
    AIST_MODELS, TRANSFER_MODELS, aist_inputs, frozen_predictor, lafan_inputs, require, setup_device,
)
from boundary_evaluation import (
    CONDITION_WEIGHTS, FRAMES, PRIMARY, WindowGrid, calibrate_velocity, calibration_batch, predict,
)
from boundary_experiment import initialize_dependencies
from bridge_ablation import TRAINING_SEEDS
from kernel_test import digest, now, read_json, verify_file, write_json
from pilot import seed_everything

PLAN = "0487a5f99db2733d3bb6802c29cc74dabd4760e030d4ba5e86b28e537e314b31"
PROFILES = ("full", "edge_only", "constant", "exponential", "independent", "ordered", "monotone")
THRESHOLD = 1e-11


def finite_envelope(a, b, r, w):
    """Sharp bound when the weighted baseline norm is also known."""
    s = np.sqrt(2 * a * r)
    y = np.minimum(s, np.maximum(b, a * w))
    radicand = r**2 + 2 * r * (a * w**2 - y * w)
    require(np.all(radicand >= -1e-12), "Infeasible three-moment bound")
    return (y - b) * w + np.sqrt(np.maximum(0., radicand)) - r


def chain_minimum(gradient, caps):
    """Minimize a linear functional over the bounded nonincreasing cone section."""
    require(gradient.shape == caps.shape and (caps >= 0).all(), "Invalid caps")
    levels = np.minimum.accumulate(caps)
    jumps = levels - np.r_[levels[1:], 0.]
    best = np.minimum.accumulate(np.r_[0., np.cumsum(gradient)])[1:]
    return float(jumps @ best)


def verify_linear(gradient, caps):
    val = chain_minimum(gradient, caps)
    size = len(caps)
    lp = linprog(gradient * 1e7, A_ub=np.diff(np.eye(size), axis=0), b_ub=np.zeros(size - 1),
                 bounds=list(zip(np.zeros(size), caps)), method="highs")
    require(lp.success and abs(val - lp.fun / 1e7) < 1e-10, "LP disagrees with chain minimum")
    return val


def by_depth(batch, y):
    return np.vstack([np.bincount(batch.depth, weights=y * weights, minlength=FRAMES)
                      for weights in (batch.point_weight, batch.junction_weight)])


@torch.inference_mode()
def diagnose(grid, model, fit, speed, counts):
    """Reconstruct statistics in float64 and compare to sealed calibration receipts."""
    require(grid.calibration and abs(speed - fit["velocity_factor"]) < 1e-12, "Wrong calibration velocity")
    shape = (len(PRIMARY), 2, FRAMES)
    total = np.zeros(shape)
    a, b, r, slope = (np.zeros(shape) for _ in range(4))
    changes = {arm: np.zeros(shape) for arm in PROFILES}
    curves = {arm: np.asarray(fit["curves"][arm]) for arm in PROFILES}
    for i, cond in enumerate(PRIMARY):
        for span, target, mask, observed in grid.samples(cond):
            inputs, q, _ = predict(model, target, mask, observed)
            batch = calibration_batch(grid, cond, counts, span, target, observed, q, inputs)
            direction = batch.position + speed * batch.velocity
            length = np.linalg.norm(batch.residual, axis=-1)
            quadratic, linear = norm_majorizer(batch.residual, direction)
            a[i] += by_depth(batch, quadratic)
            b[i] += by_depth(batch, linear)
            r[i] += by_depth(batch, length)
            total[i] += by_depth(batch, np.ones_like(length))
            for arm, w in curves.items():
                diff = batch.residual - w[batch.depth, None] * direction
                distance = np.linalg.norm(diff, axis=-1)
                changes[arm][i] += by_depth(batch, distance - length)
                if arm == "monotone":
                    dot = -np.einsum("ij,ij->i", diff, direction)
                    subgrad = np.divide(dot, distance, out=np.zeros_like(dot), where=distance > 0)
                    slope[i] += by_depth(batch, subgrad)

    def pool(x):
        return sum(CONDITION_WEIGHTS[c] * row[0] for c, row in zip(PRIMARY, x, strict=True))

    require(np.max(np.abs(np.stack((a, b), axis=2) - fit["protected"])) < 1e-10,
            "Calibration coefficients changed on replay")
    replay_error = np.max(np.abs(changes["monotone"] - fit["changes"]))
    require(replay_error < THRESHOLD, "Calibration losses changed on replay")
    g, w = pool(slope)[1:], curves["monotone"][1:]
    caps = np.asarray(fit["curves"]["caps"])[1:]
    regret = float(g @ w - verify_linear(g, caps))
    require(regret > -THRESHOLD, "Negative gap")
    for arm, profile in curves.items():
        observed = changes[arm]
        upper = a * profile**2 - b * profile
        finite = finite_envelope(a, b, r, profile)
        require(np.max(observed - finite) < THRESHOLD and np.max(finite - upper) < THRESHOLD,
                "Invalid envelope ordering")
        require((np.abs(observed[total == 0]) < THRESHOLD).all(), "Loss without support")
        actual, uncertified = np.count_nonzero(observed > THRESHOLD), np.count_nonzero(upper > THRESHOLD)
        if arm == "monotone":
            require(actual == uncertified == 0, "Protected solution failed")
        yield {"arm": arm, "baseline": float(pool(r).sum()), "actual_reduction": float(-pool(observed).sum()),
               "two_stat_reduction": float(-pool(upper).sum()), "finite_reduction": float(-pool(finite).sum()),
               "protected_cells": int(np.count_nonzero(total)), "positive_upper": int(uncertified),
               "increased_losses": int(actual), "max_increase": max(0., float(observed.max())),
               "gain_difference": float(np.abs(profile - curves["monotone"]).max()),
               "optimality_gap_bound": max(regret, 0.) if arm == "monotone" else "",
               "max_replay_error": float(replay_error)}


def run(args):
    require(digest(args.plan) == PLAN, "Diagnostic plan changed")
    hardware = setup_device()
    initialize_dependencies(args.runs / f"diagnostics-cache-{args.dataset}-{args.folds[0]}")
    for fold in args.folds:
        folder = args.runs / args.dataset / f"fold{fold}"
        out = args.runs / "diagnostics" / args.dataset / f"fold{fold}"
        out.mkdir(exist_ok=True, parents=True)
        frozen = read_json(folder / "frozen.json")
        identity = read_json(verify_file(frozen["inputs"]))
        require((identity["dataset"], identity["fold"], identity["subject5_accessed"]) ==
                (args.dataset, fold, False), "Diagnostic split mismatch")
        if args.dataset == "aist":
            cache, split, archive = aist_inputs(args.input, fold)
        else:
            cache, split, archive = args.input, lafan_inputs(args.input, fold), None
        grid = WindowGrid(cache, split["val"], hardware, calibration=True)
        speed, counts = calibrate_velocity(grid)
        for key, file in frozen["calibrations"].items():
            record = read_json(verify_file(file))
            require(grid.evidence() == record["grid"], "Diagnostic mask stream changed")
            path = out / (key + ".json")
            provenance = {"calibration": file["sha256"], "source": digest(Path(__file__)), "plan": PLAN}
            if path.exists():
                require(read_json(path)["provenance"] == provenance, "Diagnostic resume mismatch")
                continue
            method, seed = record["method"], record["seed"]
            seed_everything(seed)
            model, sha, _ = frozen_predictor(method, seed, fold, hardware, folder / "models" / key, archive)
            require(sha == record["checkpoint_sha256"], "Diagnostic predictor changed")
            rows = list(diagnose(grid, model, record["fit"], speed, counts))
            write_json(path, {"provenance": provenance, "rows": rows}, exclusive=True)
            print(now(), "verified", args.dataset, fold, key, flush=True)
            del model


def publish(root, output):
    rows, hashes = [], []
    for dataset, folds, models in (("aist", range(5), AIST_MODELS), ("lafan", range(1, 5), TRANSFER_MODELS)):
        for fold in folds:
            frozen = read_json(root / dataset / f"fold{fold}" / "frozen.json")
            for model in models:
                for seed in TRAINING_SEEDS:
                    key = f"{model}-{seed}"
                    item = frozen["calibrations"][key]
                    info = read_json(verify_file(item))
                    path = root / "diagnostics" / dataset / f"fold{fold}" / (key + ".json")
                    data = read_json(path)
                    require(data["provenance"] == {"calibration": item["sha256"], "source": digest(Path(__file__)),
                                                  "plan": PLAN}, "Wrong diagnostic reference")
                    require([row["arm"] for row in data["rows"]] == list(PROFILES), "Missing diagnostic")
                    require(abs(data["rows"][-1]["actual_reduction"] - info["fit"]["observed_reduction"])
                            < THRESHOLD, "Unmatched calibration result")
                    prefix = dict(dataset=dataset, fold=fold, backbone=model, seed=seed)
                    hashes.append({**prefix, "sha256": digest(path)})
                    rows.extend({**prefix, **row} for row in data["rows"])
    output.mkdir(parents=True, exist_ok=False)
    path = output / "boundary_diagnostics.csv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "boundary_diagnostics_manifest.json", {
        "source_sha256": digest(Path(__file__)), "plan_sha256": PLAN, "records": hashes,
        "tables": {path.name: {"sha256": digest(path), "rows": len(rows)}},
    }, exclusive=True)
    print(len(rows), "diagnostic records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--dataset", choices=("aist", "lafan"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--publish", type=Path)
    options = parser.parse_args()
    if options.publish:
        publish(options.runs, options.publish)
    else:
        require(options.input and options.folds and options.dataset and options.plan, "Missing diagnostics input")
        run(options)
