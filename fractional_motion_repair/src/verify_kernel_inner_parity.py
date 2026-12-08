"""Verify original and cached ECB-TGL predictions on every fold-0 inner window."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from bridge_ablation import MASK_SEEDS
from fractional_screen import build_long_expert, build_short_expert, load_checkpoint
from kernel_test import STAGE, digest, evaluation_runtime, read_json, source_hashes, write_json
from pilot import DurationAwareExpertRouter, make_mask, seed_everything
from raw_suite import RawWindowDataset
from revision_splits import revision_split


FOLD = 0
TRAINING_SEED = 20261201
FRAMES = 128
STRIDE = 128
BATCH_SIZE = 32
MAX_ERROR = 1e-5


def configure_runtime(device: torch.device, seed: int) -> dict:
    """Match the precision flags of the original milestone-C evaluation."""
    seed_everything(seed)
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    runtime = evaluation_runtime(device)
    if runtime["autocast_enabled"]:
        raise ValueError("D2 requires float32 evaluation without autocast")
    return runtime


def revision_checkpoint_run(frozen: dict) -> dict:
    """Read checkpoint metadata while leaving the held-out motion windows closed."""
    if (
        frozen.get("stage") != STAGE or frozen.get("models_frozen") is not True
        or frozen.get("test_set_accessed") is not False or frozen.get("bridge") != "B3"
        or frozen.get("checkpoint_selection") != "inner_validation_only"
        or frozen.get("proposed_method") != "B3_K5"
        or (frozen.get("frames"), frozen.get("stride"), frozen.get("batch_size"), frozen.get("num_workers"))
        != (FRAMES, STRIDE, BATCH_SIZE, 0)
    ):
        raise ValueError("Expected the reviewed milestone-C freeze metadata")
    runs = [run for run in frozen["runs"] if (run["fold"], run["seed"]) == (FOLD, TRAINING_SEED)]
    if len(runs) != 1:
        raise ValueError("Checkpoint metadata must contain exactly one fold-0, seed-20261201 run")
    return runs[0]


def inner_dataset(cache: Path, ignore: Path, frozen: dict, run: dict) -> RawWindowDataset:
    metadata = cache / "metadata.npz"
    if digest(metadata) != frozen["metadata"]["sha256"] or digest(ignore) != frozen["ignore_list"]["sha256"]:
        raise ValueError("Cache sequence metadata or ignore list differs from the reviewed fold")
    stat = (cache / "motions_f32.npy").stat()
    if {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns} != frozen["motion_file_stat"]:
        raise ValueError("Raw motion cache differs from the immutable freeze by size or timestamp")
    with np.load(metadata, allow_pickle=False) as values:
        names = values["names"].astype(str)
    splits, split = revision_split(names, FOLD, ignore)
    if split != run["split"] or np.intersect1d(splits["val"], splits["test"]).size:
        raise ValueError("Inner-validation membership differs from the frozen split")
    dataset = RawWindowDataset(
        cache, splits["val"], FRAMES, mode="fixed", seed=TRAINING_SEED, stride=STRIDE,
    )
    if not len(dataset) or {index for index, _ in dataset.records} != set(splits["val"]):
        raise ValueError("A fold-0 inner-validation sequence is missing from the fixed windows")
    return dataset


def load_router(run: dict, method: str, variant: str, device: torch.device):
    from kernel_test import verify_file

    record = run["methods"][method]
    if record["variant"] != variant:
        raise ValueError(f"Unexpected checkpoint variant for {method}")
    long_expert, _ = build_long_expert(variant)
    if load_checkpoint(long_expert, verify_file(record["checkpoint"]))["missing"]:
        raise ValueError(f"Checkpoint does not fill every parameter for {method}")
    short = build_short_expert(verify_file(run["short_checkpoint"]), device)
    router = DurationAwareExpertRouter(short, long_expert).to(device).eval()
    return router, getattr(long_expert.backbone, "memory", None)


@torch.no_grad()
def compare_condition(router, memory, loader, dataset, condition: str, seed: int, device: torch.device) -> dict:
    generator = torch.Generator().manual_seed(seed)
    sums = np.zeros((2, len(dataset.names)), dtype=np.float64)
    point_sums = np.zeros(2, dtype=np.float64)
    window_counts = np.zeros(len(dataset.names), dtype=np.int64)
    point_count = 0
    cursor = 0
    max_difference = 0.0

    for motion in loader:
        motion = motion.to(device, non_blocking=True)
        mask = make_mask(len(motion), FRAMES, motion.shape[2], condition, generator).to(device, non_blocking=True)
        with patch.object(memory, "_band_features", memory._reference_band_features):
            original = router(motion, mask)
        optimized = router(motion, mask)
        difference = float((optimized - original).abs().max())
        if not math.isfinite(difference):
            raise FloatingPointError("Nonfinite prediction difference in inner-validation comparison")
        max_difference = max(max_difference, difference)

        missing = mask[..., 0] == 0
        counts = missing.sum(dim=(1, 2)).cpu().numpy()
        indices = np.asarray([index for index, _ in dataset.records[cursor:cursor + len(motion)]])
        cursor += len(motion)
        if np.any(counts <= 0):
            raise ValueError("Every validation window must have masked points")
        np.add.at(window_counts, indices, 1)
        point_count += int(counts.sum())
        for position, prediction in enumerate((original, optimized)):
            distances = torch.linalg.vector_norm(prediction - motion, dim=-1)
            totals = (distances * missing).sum(dim=(1, 2), dtype=torch.float64).cpu().numpy()
            np.add.at(sums[position], indices, totals / counts)
            point_sums[position] += float(totals.sum())

    seen = window_counts > 0
    if cursor != len(dataset) or not seen.any():
        raise ValueError("Did not evaluate the complete ordered inner-validation loader")
    sequence_means = (sums[:, seen] / window_counts[seen]).mean(axis=1)
    point_means = point_sums / point_count
    if not np.isfinite(sequence_means).all() or not np.isfinite(point_means).all():
        raise FloatingPointError("Nonfinite inner-validation score")
    rounded_match = all(f"{pair[0]:.6f}" == f"{pair[1]:.6f}" for pair in (sequence_means, point_means))
    return {
        "condition": condition,
        "mask_seed": seed,
        "windows": cursor,
        "sequences": int(seen.sum()),
        "max_abs_output_difference": max_difference,
        "reference_mpjpe_window_mean": float(sequence_means[0]),
        "optimized_mpjpe_window_mean": float(sequence_means[1]),
        "reference_mpjpe_point_weighted": float(point_means[0]),
        "optimized_mpjpe_point_weighted": float(point_means[1]),
        "mpjpe_same_at_six_decimals": rounded_match,
        "passed": max_difference <= MAX_ERROR and rounded_match,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision-freeze", required=True, type=Path)
    parser.add_argument("--raw-cache-dir", required=True, type=Path)
    parser.add_argument("--ignore-list", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    runtime = configure_runtime(device, TRAINING_SEED)
    frozen = read_json(args.revision_freeze)
    run = revision_checkpoint_run(frozen)
    if frozen["mask_seeds"] != MASK_SEEDS:
        raise ValueError("Mask seeds differ from the reviewed protocol")
    dataset = inner_dataset(args.raw_cache_dir, args.ignore_list, frozen, run)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    router, memory = load_router(run, "B3_K5", "B3_K5", device)
    if memory is None or memory.mode != "tempered":
        raise ValueError("Expected the three-band tempered kernel adapter")

    args.out_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    condition = "mixed"
    row = compare_condition(router, memory, loader, dataset, condition, MASK_SEEDS[condition], device)
    rows.append(row)
    print(json.dumps(row, allow_nan=False), flush=True)
    receipt = {
        "stage": "d2_inner_validation_inference_parity",
        "test_set_accessed": False,
        "fold": FOLD, "training_seed": TRAINING_SEED, "method": "ECB-TGL",
        "frames": FRAMES, "stride": STRIDE, "batch_size": BATCH_SIZE,
        "tail_aligned_window_included": True,
        "score_weighting": "mean over masked joints per window, windows per sequence, then equal sequence weight; pooled points also recorded",
        "runtime": runtime,
        "threshold_max_abs": MAX_ERROR,
        "max_abs_output_difference": max(row["max_abs_output_difference"] for row in rows),
        "checkpoint_freeze_sha256": digest(args.revision_freeze),
        "split_sha256": hashlib.sha256(json.dumps(run["split"], sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "metadata_sha256": frozen["metadata"]["sha256"],
        "ignore_list_sha256": frozen["ignore_list"]["sha256"],
        "short_checkpoint_sha256": run["short_checkpoint"]["sha256"],
        "long_checkpoint_sha256": run["methods"]["B3_K5"]["checkpoint"]["sha256"],
        "source_sha256": source_hashes(),
        "conditions": rows,
        "passed": all(row["passed"] for row in rows),
    }
    write_json(args.out_dir / "kernel_inner_parity.json", receipt, exclusive=True)
    if not receipt["passed"]:
        raise SystemExit("Inner-validation inference parity failed; preserved the per-condition results")


if __name__ == "__main__":
    main()
