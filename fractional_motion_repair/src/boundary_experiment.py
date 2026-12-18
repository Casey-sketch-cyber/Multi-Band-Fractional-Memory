"""Train development backbones when needed, freeze corrections, and score once per split."""

from __future__ import annotations

import argparse
import os
import sys
import time
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from baseline_test import environment
from boundary_correction import correct
from boundary_data import (
    AIST_MODELS, D1B_SHA, LAFAN_HASHES, PLAN, TRANSFER_MODELS, aist_inputs, frozen_predictor,
    lafan_inputs, require, setup_device, train_lafan,
)
from boundary_evaluation import WindowGrid, calibrate, calibrate_velocity, score
from bridge_ablation import TRAINING_SEEDS
from kernel_test import digest, evaluation_runtime, file_record, now, read_json, source_hashes, verify_file, write_json
from pilot import parameter_count, seed_everything

PLAN_SHA = "105afec3138a5dd9468933818921394222852a8bcb718c9a8f99e84bebeb969a"


def identity(dataset, fold, device):
    require(digest(PLAN) == PLAN_SHA, "The declared development design changed")
    return {"dataset": dataset, "fold": fold, "plan_sha256": PLAN_SHA, "sources": source_hashes(),
            "role": "post_hoc_development" if dataset == "aist" else "development_subject_transfer",
            "subject5_accessed": False, "inputs": {"d1b": D1B_SHA} if dataset == "aist" else LAFAN_HASHES,
            "runtime": evaluation_runtime(device), "dependencies": environment()}


def initialize_dependencies(workspace):
    """Keep PyPOTS/tsdb initialization under the run cache."""
    directory = workspace.resolve() / "packages"
    (directory / ".pypots" / "tsdb").mkdir(parents=True, exist_ok=True)
    expand = os.path.expanduser

    def redirect(path):
        if path == "~" and sys._getframe(1).f_globals.get("__name__") == "tsdb.utils.config":
            return str(directory)
        return expand(path)

    with patch("os.path.expanduser", redirect):
        from pypots.nn.modules.saits import BackboneSAITS
        require(BackboneSAITS is not None, "Missing SAITS")


def prepare(args, fold, device):
    folder = args.output / args.dataset / f"fold{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    if args.dataset == "aist":
        cache, split, archived = aist_inputs(args.input, fold)
        methods = AIST_MODELS
    else:
        cache, split, archived = args.input, lafan_inputs(args.input, fold), None
        methods = TRANSFER_MODELS
    require(sum(map(len, split.values())) == len(set().union(*map(set, split.values()))), "Overlapping splits")
    jobs = list(product(methods, TRAINING_SEEDS))
    binding = identity(args.dataset, fold, device)
    record = folder / "inputs.json"
    if record.exists():
        require(read_json(record) == binding, "Input, source or runtime changed")
    else:
        write_json(record, binding, exclusive=True)
    print(now(), args.dataset, fold, args.stage, "verified", flush=True)
    if args.stage == "fit":
        fit_partition(cache, split, fold, device, folder, jobs, archived)
    else:
        evaluate_partition(cache, split, fold, device, folder, jobs, archived)


@torch.inference_mode()
def benchmark(model, grid, fit):
    """Paired forward timings, excluding data loading and transfer, on calibration data."""
    rows = []
    gains = grid.target.new_tensor(fit["curves"]["monotone"])
    for condition in ("limb96", "temporal48"):
        _, target, mask, observed = next(grid.samples(condition))
        inputs = torch.where(mask.bool(), target, 0.)
        timings = {"base": [], "corrected": []}
        for repeat in range(60):
            for arm in (("base", "corrected") if repeat % 2 == 0 else ("corrected", "base")):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                prediction = model(inputs, mask)
                if arm == "corrected":
                    prediction = correct(prediction, inputs, observed, fit["velocity_factor"], gains)
                end.record()
                end.synchronize()
                if repeat >= 10:
                    timings[arm].append(start.elapsed_time(end))
        for arm, samples in timings.items():
            rows.append({"condition": condition, "arm": arm, "batch": len(target),
                         "repeats": len(samples), "median_ms": float(np.median(samples)),
                         "q25_ms": float(np.percentile(samples, 25)), "q75_ms": float(np.percentile(samples, 75))})
    return rows


def fit_partition(cache, split, fold, device, folder, jobs, archived):
    grid = WindowGrid(cache, split["val"], device, calibration=True)
    speed, counts = calibrate_velocity(grid)
    freezes = {}
    for method, seed in jobs:
        key = f"{method}-{seed}"
        destination = folder / "models" / key
        if archived is None and not (destination / "receipt.json").exists():
            print(now(), "train", fold, key, flush=True)
            train_lafan(cache, fold, method, seed, destination, device)
        seed_everything(seed)
        model, sha, epoch = frozen_predictor(method, seed, fold, device, destination, archived)
        path = folder / "calibration" / (key + ".json")
        if path.exists():
            prior = read_json(path)
            require(prior["checkpoint_sha256"] == sha and prior["grid"] == grid.evidence(),
                    "Calibration resume mismatch")
        else:
            before = time.perf_counter()
            fit = calibrate(grid, model, speed, counts)
            seconds = time.perf_counter() - before
            timing = benchmark(model, grid, fit) if fold == 0 and seed == TRAINING_SEEDS[0] else []
            path.parent.mkdir(exist_ok=True)
            write_json(path, {"method": method, "seed": seed, "selected_epoch": epoch,
                              "parameters": parameter_count(model), "checkpoint_sha256": sha,
                              "grid": grid.evidence(), "fit": fit,
                              "seconds": seconds, "timing": timing, "completed": now()}, exclusive=True)
            print(now(), "calibrated", fold, key, flush=True)
        freezes[key] = file_record(path)
        del model
    freeze = folder / "frozen.json"
    record = {"inputs": file_record(folder / "inputs.json"), "calibrations": freezes,
              "evaluation_partition_accessed": False}
    if freeze.exists():
        require(read_json(freeze) == record, "Refusing to modify the freeze")
    else:
        write_json(freeze, record, exclusive=True)
    print(now(), "frozen", fold, digest(freeze), flush=True)


def evaluate_partition(cache, split, fold, device, folder, jobs, archived):
    freeze = folder / "frozen.json"
    record = read_json(freeze)
    require(verify_file(record["inputs"]) == (folder / "inputs.json").resolve(), "Invalid input binding")
    paths = record["calibrations"]
    require(set(paths) == {f"{m}-{s}" for m, s in jobs}, "Wrong frozen model grid")
    fits = {key: read_json(verify_file(entry)) for key, entry in paths.items()}
    # Materialize the evaluation motions only after every curve in this split is frozen.
    grid = WindowGrid(cache, split["test"], device, calibration=False)
    destination = folder / "evaluation"
    destination.mkdir(exist_ok=True)
    frozen_sha = digest(freeze)
    outputs = {}
    for method, seed in [("interpolation", 0), *jobs]:
        key = f"{method}-{seed}"
        path = destination / (key + ".json")
        intent = destination / (key + ".intent.json")
        if path.exists():
            prior = read_json(path)
            require(prior["freeze_sha256"] == frozen_sha and prior["grid"] == grid.evidence(),
                    "Evaluation resume mismatch")
        else:
            model, fit = None, None
            if seed:
                seed_everything(seed)
                model, sha, _ = frozen_predictor(method, seed, fold, device, folder / "models" / key, archived)
                require(sha == fits[key]["checkpoint_sha256"], "Predictor changed after calibration")
                fit = fits[key]["fit"]
            write_json(intent, {"started": now(), "freeze_sha256": frozen_sha,
                                "method": method, "seed": seed}, exclusive=True)
            before = time.perf_counter()
            cells = list(score(grid, model, fit))
            write_json(path, {"grid": grid.evidence(), "method": method, "seed": seed,
                              "freeze_sha256": frozen_sha, "cells": cells,
                              "seconds": time.perf_counter() - before, "completed": now()}, exclusive=True)
            print(now(), "evaluated", fold, key, flush=True)
            del model
        outputs[key] = file_record(path)
    require(digest(freeze) == frozen_sha, "Modified freeze")
    complete = folder / "complete.json"
    if complete.exists():
        require(read_json(complete)["results"] == outputs, "Completed result changed")
    else:
        write_json(complete, {"results": outputs, "freeze": file_record(freeze),
                              "completed": now()}, exclusive=True)
    print(now(), "complete", fold, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("aist", "lafan"), required=True)
    parser.add_argument("--input", required=True, type=Path, help="D1b freeze or LaFAN1 development cache")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--folds", nargs="+", type=int, required=True)
    parser.add_argument("--stage", choices=("fit", "evaluate"), required=True)
    args = parser.parse_args()
    valid = range(5) if args.dataset == "aist" else range(1, 5)
    require(set(args.folds).issubset(valid) and len(set(args.folds)) == len(args.folds), "Invalid folds")
    args.input, args.output = args.input.resolve(), args.output.resolve()
    device = setup_device()
    initialize_dependencies(args.output / f"cache-{os.getpid()}")
    for fold in args.folds:
        prepare(args, fold, device)


if __name__ == "__main__":
    main()
