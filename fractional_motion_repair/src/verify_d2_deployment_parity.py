"""Compare the evaluation and deployment CUDA modes on every fold-0 inner window."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from benchmark_d2 import (
    CUDNN_MODES, DEPLOYMENT_PARITY_METHODS, DEPLOYMENT_PARITY_STAGE, DEPLOYMENT_PARITY_TOLERANCE,
    cudnn_settings, gpu_identity,
)
from bridge_ablation import MASK_SEEDS
from kernel_test import digest, evaluation_runtime, read_json, source_hashes, write_json
from pilot import make_mask
from verify_kernel_inner_parity import (
    BATCH_SIZE, FOLD, FRAMES, TRAINING_SEED, configure_runtime, inner_dataset, load_router, revision_checkpoint_run,
)


CONDITION = "mixed"
EXPECTED_WINDOWS = 938


def finite_float(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def relative_difference(evaluation: float | None, deployment: float | None) -> float | None:
    if evaluation is None or deployment is None or evaluation <= 0:
        return None
    return finite_float(abs(deployment - evaluation) / evaluation)


@torch.no_grad()
def compare_modes(router, loader, dataset, device: torch.device) -> dict:
    generator = torch.Generator().manual_seed(MASK_SEEDS[CONDITION])
    sums = {mode: np.zeros(len(dataset.names), dtype=np.float64) for mode in CUDNN_MODES}
    window_counts = np.zeros(len(dataset.names), dtype=np.int64)
    max_difference = 0.0
    cursor = 0
    for motion in loader:
        motion = motion.to(device, non_blocking=True)
        mask = make_mask(len(motion), FRAMES, motion.shape[2], CONDITION, generator).to(device, non_blocking=True)
        missing = mask[..., 0] == 0
        counts = missing.sum(dim=(1, 2)).cpu().numpy()
        if np.any(counts <= 0):
            raise ValueError("Every validation window must have masked points")
        indices = np.asarray([index for index, _ in dataset.records[cursor:cursor + len(motion)]])
        cursor += len(motion)
        np.add.at(window_counts, indices, 1)

        predictions = {}
        for mode in CUDNN_MODES:
            with cudnn_settings(mode):
                prediction = router(motion, mask)
            predictions[mode] = prediction
            distances = torch.linalg.vector_norm(prediction - motion, dim=-1)
            totals = (distances * missing).sum(dim=(1, 2), dtype=torch.float64).cpu().numpy()
            np.add.at(sums[mode], indices, totals / counts)
        difference = finite_float((predictions["deployment"] - predictions["evaluation"]).abs().max().item())
        max_difference = max(max_difference, difference) if max_difference is not None and difference is not None else None

    seen = window_counts > 0
    if cursor != len(dataset) or not seen.any():
        raise ValueError("Did not evaluate the complete ordered inner-validation loader")
    # Match the protocol's mpjpe_window_mean: equal window weight inside each sequence, then equal sequence weight.
    evaluation, deployment = (
        finite_float((sums[mode][seen] / window_counts[seen]).mean()) for mode in ("evaluation", "deployment")
    )
    relative = relative_difference(evaluation, deployment)
    return {
        "evaluation_mpjpe_window_mean": evaluation,
        "deployment_mpjpe_window_mean": deployment,
        "mpjpe_relative_difference": relative,
        "max_abs_output_difference": max_difference,
        "passed": max_difference is not None and relative is not None and relative <= DEPLOYMENT_PARITY_TOLERANCE,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision-freeze", required=True, type=Path)
    parser.add_argument("--raw-cache-dir", required=True, type=Path)
    parser.add_argument("--ignore-list", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    configure_runtime(device, TRAINING_SEED)
    _, gpu = gpu_identity(device)
    runtime_by_cudnn_mode = {}
    for mode in CUDNN_MODES:
        with cudnn_settings(mode):
            runtime_by_cudnn_mode[mode] = evaluation_runtime(device)

    frozen = read_json(args.revision_freeze)
    run = revision_checkpoint_run(frozen)
    if frozen["mask_seeds"] != MASK_SEEDS:
        raise ValueError("Mask seeds differ from the reviewed protocol")
    dataset = inner_dataset(args.raw_cache_dir, args.ignore_list, frozen, run)
    if len(dataset) != EXPECTED_WINDOWS:
        raise ValueError(f"Expected all {EXPECTED_WINDOWS} frozen inner-validation windows, found {len(dataset)}")
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    args.out_dir.mkdir(parents=True, exist_ok=False)
    methods = {}
    for method, checkpoint_method in DEPLOYMENT_PARITY_METHODS.items():
        variant = "continued" if checkpoint_method == "B0" else checkpoint_method
        router, memory = load_router(run, checkpoint_method, variant, device)
        if memory is not None and memory.use_fused_inference:
            raise ValueError(f"Expected the default reference inference path for {method}")
        row = compare_modes(router, loader, dataset, device)
        row["long_checkpoint_sha256"] = run["methods"][checkpoint_method]["checkpoint"]["sha256"]
        methods[method] = row
        print(json.dumps({"method": method, **row}, allow_nan=False), flush=True)
        del router, memory

    receipt = {
        "stage": DEPLOYMENT_PARITY_STAGE,
        "test_set_accessed": False,
        "fold": FOLD,
        "training_seed": TRAINING_SEED,
        "checkpoint_freeze_sha256": digest(args.revision_freeze),
        "split_sha256": hashlib.sha256(json.dumps(run["split"], sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "windows": len(dataset),
        "sequences": len({index for index, _ in dataset.records}),
        "condition": CONDITION,
        "mask_seed": MASK_SEEDS[CONDITION],
        "mpjpe_relative_tolerance": DEPLOYMENT_PARITY_TOLERANCE,
        "score_weighting": "mean over masked joints per window, equal-weight windows per sequence, then equal sequence weight",
        "gpu": gpu,
        "runtime_by_cudnn_mode": runtime_by_cudnn_mode,
        "short_checkpoint_sha256": run["short_checkpoint"]["sha256"],
        "source_sha256": source_hashes(),
        "methods": methods,
        "passed": all(row["passed"] for row in methods.values()),
    }
    write_json(args.out_dir / "deployment_parity.json", receipt, exclusive=True)
    if not receipt["passed"]:
        raise SystemExit("Deployment parity failed; preserved the results in deployment_parity.json")


if __name__ == "__main__":
    main()
