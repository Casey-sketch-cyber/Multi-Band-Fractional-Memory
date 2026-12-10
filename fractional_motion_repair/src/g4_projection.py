"""Execute the reviewed G4 paired endpoint projection analysis."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from baseline_test import environment, load_method, method_config, verify_motions
from kernel_test import digest, evaluation_runtime, file_record, now, read_json, source_hashes, verify_file, write_json
from pilot import PilotConfig, choreography_group, make_mask, seed_everything
from raw_suite import RawWindowDataset, write_csv
from revision_metrics import mean_or_none, window_diagnostic_totals
from revision_splits import revision_split


ROOT = Path(__file__).resolve().parents[2]
REVISION = ROOT / "fractional_motion_repair/results/revision"
PLAN = Path("docs/revision/analysis_plans/G4.md")
APPROVAL_COMMIT = "60090fccce96caf6d99ab2a988c79c2384fe4725"
APPROVAL_URL = "https://github.com/Casey-sketch-cyber/Multi-Band-Fractional-Memory/pull/52#issuecomment-7580746791"
METHODS = ("bigru", "transformer", "patch_transformer", "saits")
SEEDS = (20261201, 20261202, 20261203)
CONDITIONS = ("limb24", "limb36", "limb48", "limb60", "limb72", "limb84", "limb96", "temporal32", "temporal48", "mixed")
MASK_SEEDS = {condition: 20271101 + i for i, condition in enumerate(CONDITIONS)}
ENDPOINTS = {**{condition: (condition,) for condition in CONDITIONS}, "L": CONDITIONS[3:7], "W": CONDITIONS[7:9]}
METRICS = {"mpjpe_window_mean": "missing_points", "endpoint_velocity_jump_error": "endpoint_velocity_jump_points"}
PARITY_TOLERANCE = 1e-6
BOOTSTRAP_SEED = 20261114
REPETITIONS = 10_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def evidence(d1b):
    """Verify model and metadata identities without opening a motion window."""
    approval_blob = git("show", f"{APPROVAL_COMMIT}:{PLAN.as_posix()}")
    git("merge-base", "--is-ancestor", APPROVAL_COMMIT, "origin/main")
    require((ROOT / PLAN).read_bytes() == approval_blob, "G4 analysis plan differs from Claude's approved merge")
    freeze_path = d1b / "test/test_freeze.json"
    d1b_freeze = read_json(freeze_path)
    public = read_json(REVISION / "main_table_freeze_evidence.json")
    manifest = read_json(REVISION / "baseline_test_manifest.json")
    table = read_json(REVISION / "main_table_manifest.json")
    audit = REVISION / "main_table_reference_audit.json"
    scores = d1b / "summary/baseline_test.csv"
    scores_by_sequence = d1b / "summary/baseline_sequence_results.csv"
    freeze_sha = digest(freeze_path)
    require(
        public["freeze_sha256"] == manifest["freeze_sha256"] == table["baseline_freeze_sha256"] == freeze_sha
        and d1b_freeze["models_frozen"] is True and d1b_freeze["test_set_accessed"] is False
        and manifest["test_set_accessed"] is True and manifest["rows"] == 1050
        and digest(scores) == manifest["result_sha256"] and digest(scores_by_sequence) == manifest["sequence_result_sha256"]
        and read_json(d1b / "summary/baseline_test_manifest.json") == manifest
        and digest(audit) == public["reference_agreement"]["sha256"] == d1b_freeze["reference_agreement"]["sha256"],
        "D1b reference artifacts differ from published receipts",
    )
    require(
        (d1b_freeze["frames"], d1b_freeze["stride"], d1b_freeze["batch_size"], d1b_freeze["num_workers"]) == (128, 128, 32, 0)
        and d1b_freeze["training_seeds"] == list(SEEDS) and d1b_freeze["mask_seeds"] == MASK_SEEDS
        and d1b_freeze["dependencies"] == environment() and environment()["pypots"] == "1.5",
        "D1b configuration or runtime dependencies differ",
    )
    verify_motions(d1b_freeze)
    cache = Path(d1b_freeze["raw_cache_dir"])
    metadata = verify_file(d1b_freeze["metadata"])
    ignore = verify_file(d1b_freeze["ignore_list"])
    require(metadata == cache / "metadata.npz", "Unexpected metadata path")
    with np.load(metadata, allow_pickle=False) as data:
        names = data["names"].astype(str)
        lengths = data["lengths"]

    runs = {(run["fold"], run["seed"]): run for run in d1b_freeze["runs"]}
    require(len(d1b_freeze["runs"]) == len(runs) == 15 and set(runs) == set(product(range(5), SEEDS)), "D1b incomplete run grid")
    public_runs = {(run["fold"], run["seed"]): run["methods"] for run in public["checkpoints"]}
    source_dir = Path(d1b_freeze["training_source"]["directory"])
    require(
        all(digest(source_dir / name) == sha for name, sha in d1b_freeze["training_source"]["sha256"].items()),
        "D1b archived training code has changed",
    )
    checkpoints = []
    for (fold, seed), run in runs.items():
        for method in METHODS:
            record = run["methods"][method]
            checkpoint = verify_file(record["checkpoint"])
            evidence_paths = [verify_file(item) for item in record["evidence"]]
            training = read_json(evidence_paths[2])
            config = d1b_freeze["selected_configs"][method]
            require(
                config["epochs"] == public["checkpoint_epoch_cap"] == training["config"]["epochs"] == 300
                and 1 <= record["selected_epoch"] <= record["trained_epochs"] <= config["epochs"]
                and training["candidate_id"] == config["candidate_id"]
                and (training["fold"], training["seed"], training["test_set_accessed"]) == (fold, seed, False)
                and training["source_sha256"] == d1b_freeze["training_source"]["sha256"]
                and read_json(evidence_paths[0]) == run["split"]
                and public_runs[fold, seed][method] == {"sha256": record["checkpoint"]["sha256"], "selected_epoch": record["selected_epoch"]},
                f"D1b training provenance differs for {fold}/{seed}/{method}",
            )
            checkpoints.append({
                "fold": fold, "seed": seed, "method": method, "sha256": record["checkpoint"]["sha256"],
                "selected_epoch": record["selected_epoch"], "trained_epochs": record["trained_epochs"],
                "epoch_cap": config["epochs"], "candidate_id": config["candidate_id"],
                "training_manifest_sha256": record["evidence"][2]["sha256"],
            })
            require(checkpoint.is_file(), "Frozen checkpoint is not a file")

    folds = {}
    for fold in range(5):
        indices, split = revision_split(names, fold, ignore)
        split_path = REVISION / "splits/primary" / f"fold{fold}.json"
        require(split == read_json(split_path), f"Split contents differ for fold {fold}")
        for seed in SEEDS:
            run = runs[fold, seed]
            test_indices = [int(index) for index in indices["test"] if lengths[index] >= 128]
            require(
                split == run["split"] and test_indices == run["eligible_test_indices"]
                and names[test_indices].tolist() == run["eligible_test_sequences"],
                f"Frozen test sequence roster differs for {fold}/{seed}",
            )
        folds[str(fold)] = {"split": file_record(split_path), "split_sha256": canonical_hash(split)}

    binding = {
        "analysis_role": "post_hoc",
        "approval": {"merge_commit": APPROVAL_COMMIT, "review_url": APPROVAL_URL, "plan_sha256": digest(ROOT / PLAN)},
        "execution_commit": git("rev-parse", "HEAD").decode().strip(),
        "source_sha256": source_hashes(), "dependencies": environment(),
        "d1b_freeze": file_record(freeze_path), "d1b_sequence_scores": file_record(scores_by_sequence),
        "d1b_cell_scores": file_record(scores), "d1b_scores_manifest": file_record(REVISION / "baseline_test_manifest.json"),
        "d1b_window_audit": file_record(audit), "d1b_checkpoint_epoch_cap": 300, "checkpoints": checkpoints,
        "d1b_training_source_sha256": d1b_freeze["training_source"]["sha256"],
        "d1b_training_seeds": list(SEEDS), "mask_seeds": MASK_SEEDS,
        "metadata": d1b_freeze["metadata"], "ignore_list": d1b_freeze["ignore_list"],
        "motion_file_stat": d1b_freeze["motion_file_stat"], "folds": folds,
        "window_configuration": {"frames": 128, "stride": 128, "batch_size": 32, "num_workers": 0,
                                 "shuffle": False, "keep_tail_batch": True, "include_last_aligned_window": True},
        "runtime_by_run": manifest["runtime_by_run"],
    }
    return d1b_freeze, runs, binding


class TrackedDataset(RawWindowDataset):
    windows_read = 0

    def __getitem__(self, index):
        self.windows_read += 1
        return super().__getitem__(index)


def make_dataset(d1b, run, partition):
    cache = Path(d1b["raw_cache_dir"])
    fold, seed = run["fold"], run["seed"]
    validation_names = run["split"]["sequences"]["val"]
    if partition == "test":
        indices = np.asarray(run["eligible_test_indices"])
    else:
        with np.load(cache / "metadata.npz", allow_pickle=False) as data:
            by_name = {name: i for i, name in enumerate(data["names"].astype(str))}
        indices = np.asarray([by_name[name] for name in validation_names])
    dataset = TrackedDataset(cache, indices, 128, mode="fixed", seed=seed, stride=128)
    excluded = int((dataset.lengths[indices] < 128).sum())
    if partition == "test":
        audit = read_json(REVISION / "main_table_reference_audit.json")["folds"][str(fold)]
        require(
            len(dataset) == audit["windows"] and canonical_hash(dataset.records) == audit["fixed_ordered_window_records_sha256"]
            and canonical_hash(dataset.names[indices].tolist()) == audit["test_sequence_order_sha256"]
            and canonical_hash(indices.tolist()) == audit["test_indices_sha256"],
            f"D1b frozen window order differs for fold {fold}",
        )
        excluded = len(run["excluded_short_test_sequences"])
    return dataset, excluded, len(indices) + (excluded if partition == "test" else 0)


def project(uncovered, visible, mask):
    """Apply the independently anchored endpoint correction to each gap."""
    coords = uncovered.transpose(1, 2)
    observed = mask[..., 0].transpose(1, 2).bool()
    frames = coords.shape[2]
    indices = torch.arange(frames, device=coords.device).view(1, 1, frames)
    left = torch.where(observed, indices, -1).cummax(dim=2).values
    right = torch.where(observed, indices, frames).flip((2,)).cummin(dim=2).values.flip((2,))
    has_left, has_right = left >= 0, right < frames
    residual = coords - visible.transpose(1, 2)
    at_left = residual.gather(2, left.clamp_min(0).unsqueeze(-1).expand_as(coords))
    at_right = residual.gather(2, right.clamp_max(frames - 1).unsqueeze(-1).expand_as(coords))
    weight = ((indices - left) / (right - left).clamp_min(1)).unsqueeze(-1)
    correction = torch.where(
        (has_left & has_right).unsqueeze(-1), (1 - weight) * at_left + weight * at_right,
        torch.where(has_left.unsqueeze(-1), at_left, torch.where(has_right.unsqueeze(-1), at_right, 0.0)),
    )
    projected = torch.where(mask.bool(), visible, (coords - correction).transpose(1, 2))

    # Count one gap at its first missing frame, and each anchor each time it is used.
    missing = ~observed
    gap_start = missing.clone()
    gap_start[..., 1:] &= observed[..., :-1]
    left_use, right_use = gap_start & has_left, gap_start & has_right
    left_norm = torch.linalg.vector_norm(at_left, dim=-1).masked_fill(~left_use, 0.0)
    right_norm = torch.linalg.vector_norm(at_right, dim=-1).masked_fill(~right_use, 0.0)
    diagnostics = torch.stack((
        (left_use & right_use).sum(), (left_use & ~right_use).sum(), (~left_use & right_use).sum(),
        (gap_start & ~has_left & ~has_right).sum(), ((left_norm != 0) | (right_norm != 0)).sum(),
        left_use.sum() + right_use.sum(), left_norm.double().sum() + right_norm.double().sum(),
    ))
    return projected, diagnostics


def prediction(model, target, mask):
    visible = torch.where(mask.bool(), target, 0.0)
    original, uncovered = model(visible, mask, return_uncovered=True)
    require(bool(torch.isfinite(uncovered).all()), "Nonfinite uncovered prediction")
    projected, diagnostics = project(uncovered, visible, mask)
    original_from_dense = torch.where(mask.bool(), visible, uncovered)
    return original, original_from_dense, projected, diagnostics


@torch.inference_mode()
def evaluate_cell(model, dataset, condition, device, validation):
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    generator = torch.Generator().manual_seed(MASK_SEEDS[condition])
    totals = defaultdict(lambda: np.zeros(8, dtype=np.float64))
    diagnostics = np.zeros(7, dtype=np.float64)
    dataset.windows_read = 0

    for target in loader:
        target = target.to(device, non_blocking=True)
        offset = dataset.windows_read - len(target)
        sequence_indices = [record[0] for record in dataset.records[offset:dataset.windows_read]]
        mask = make_mask(len(target), target.shape[1], target.shape[2], condition, generator).to(device, non_blocking=True)
        native, original, projected, anchors = prediction(model, target, mask)
        if validation:
            require(torch.equal(native, original), "Native forward and reconstructed original output differ")
        diagnostics += anchors.cpu().numpy()
        missing = (1.0 - mask[..., 0]).bool()
        points = missing.sum(dim=(1, 2)).cpu().numpy()
        true_velocity = target[:, 1:] - target[:, :-1]
        batch = []
        for predicted in (original, projected):
            distance = torch.linalg.vector_norm(predicted - target, dim=-1)
            velocity = predicted[:, 1:] - predicted[:, :-1]
            evj = window_diagnostic_totals(distance, velocity - true_velocity, missing)[:, 0]
            distance_sum = torch.stack([row[supported].sum() for row, supported in zip(distance, missing, strict=True)])
            batch.append((distance_sum.cpu().numpy(), evj))
        require(np.isfinite(diagnostics).all() and all(np.isfinite(v).all() for values in batch for v in values), "Nonfinite cell metrics")
        for item, index in enumerate(sequence_indices):
            sums = totals[index]
            sums[0] += 1
            sums[1] += points[item] > 0
            sums[2] += points[item]
            require(batch[0][1][item, 1] == batch[1][1][item, 1], "EVJ support differs between predictions")
            sums[3] += float(batch[0][1][item, 1])
            for version, (distances, evj) in enumerate(batch):
                sums[4 + 2 * version] += float(distances[item]) / int(points[item]) if points[item] else 0.0
                sums[5 + 2 * version] += float(evj[item, 0])

    require(dataset.windows_read == len(dataset), "Incomplete cell window traversal")
    rows = []
    for index, values in sorted(totals.items()):
        windows, mpjpe_windows, points, evj_points, orig_m, orig_e, proj_m, proj_e = values
        rows.append({
            "sequence": str(dataset.names[index]), "sequence_index": index, "windows": int(windows),
            "mpjpe_windows": int(mpjpe_windows), "missing_points": int(points), "endpoint_velocity_jump_points": int(evj_points),
            "original_mpjpe_window_mean": mean_or_none(orig_m, mpjpe_windows),
            "original_endpoint_velocity_jump_error": mean_or_none(orig_e, evj_points),
            "projected_mpjpe_window_mean": mean_or_none(proj_m, mpjpe_windows),
            "projected_endpoint_velocity_jump_error": mean_or_none(proj_e, evj_points),
        })
    return rows, diagnostics.tolist()



def frozen_scores(binding, runs):
    expected = set(product(range(5), SEEDS, METHODS, CONDITIONS))
    summaries = {}
    with verify_file(binding["d1b_cell_scores"]).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = cell_key(row)
            if key not in expected:
                continue
            fold, seed, method, condition = key
            checkpoint = runs[fold, seed]["methods"][method]
            require(
                key not in summaries and int(row["mask_seed"]) == MASK_SEEDS[condition]
                and row["checkpoint_sha256"] == checkpoint["checkpoint"]["sha256"]
                and int(row["selected_epoch"]) == checkpoint["selected_epoch"],
                f"D1b cell receipt differs for {key}",
            )
            summaries[key] = row
    require(summaries.keys() == expected, "D1b cell summary has an incomplete G4 grid")
    sequences = defaultdict(dict)
    manifest = read_json(verify_file(binding["d1b_scores_manifest"]))
    with verify_file(binding["d1b_sequence_scores"]).open(encoding="utf-8", newline="") as handle:
        count = 0
        for row in csv.DictReader(handle):
            count += 1
            key = cell_key(row)
            if key not in expected:
                continue
            require(row["sequence"] not in sequences[key] and int(row["mask_seed"]) == MASK_SEEDS[key[-1]],
                    f"Duplicate sequence or wrong mask seed in {key}")
            sequences[key][row["sequence"]] = row
    require(count == manifest["sequence_rows"] and sequences.keys() == expected, "D1b score table has an incomplete G4 grid")
    for key in expected:
        fold, seed, _, _ = key
        run = runs[fold, seed]
        roster = dict(zip(run["eligible_test_sequences"], run["eligible_test_indices"], strict=True))
        rows = sequences[key]
        require(
            rows.keys() == roster.keys() and all(int(row["sequence_index"]) == roster[name] for name, row in rows.items())
            and len(rows) == int(float(summaries[key]["test_sequences"]))
            and sum(int(row["windows"]) for row in rows.values()) == int(float(summaries[key]["test_windows"])),
            f"D1b score roster differs for {key}",
        )
    return sequences


def cell_key(row):
    return int(row["fold"]), int(row["seed"]), row["method"], row["condition"]


def matched_scores(actual, expected, key):
    result = {metric: {"max_relative_difference": 0.0, "positive": 0, "zero": 0, "empty": 0} for metric in METRICS}
    require({row["sequence"] for row in actual} == expected.keys(), f"D1b parity sequence roster differs for {key}")
    for row in actual:
        name = row["sequence"]
        reference = expected[name]
        require(
            all(row[field] == int(reference[field]) for field in
                ("sequence_index", "windows", "missing_points", "endpoint_velocity_jump_points"))
            and row["windows"] == row["mpjpe_windows"],
            f"D1b parity support differs for {key}/{name}",
        )
        for metric, support in METRICS.items():
            observed = row["original_" + metric]
            historical = float(reference[metric]) if reference[metric] else None
            audit = result[metric]
            if historical is None:
                require(observed is None and row[support] == 0, f"D1b missing value differs for {key}/{name}/{metric}")
                audit["empty"] += 1
            elif historical == 0:
                require(observed == 0 and row[support] > 0, f"D1b zero value differs for {key}/{name}/{metric}")
                audit["zero"] += 1
            else:
                require(observed is not None and math.isfinite(historical) and historical > 0 and row[support] > 0,
                        f"D1b invalid value for {key}/{name}/{metric}")
                relative_error = abs(observed - historical) / historical
                require(relative_error <= PARITY_TOLERANCE,
                        f"D1b parity failed for {key}/{name}/{metric}: original={observed}, D1b={historical}, relative={relative_error}")
                audit["positive"] += 1
                audit["max_relative_difference"] = max(audit["max_relative_difference"], relative_error)
            row["original_" + metric] = historical
    return result


def average(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return mean_or_none(sum(values), len(values))


def expected_paths(directory):
    return {
        (fold, seed, method, condition): directory / f"fold{fold}-seed{seed}-{method}-{condition}.json"
        for fold, seed, method, condition in product(range(5), SEEDS, METHODS, CONDITIONS)
    }


def finished_receipt(directory, partition, input_sha):
    paths = expected_paths(directory)
    return {
        "partition": partition, "test_set_accessed": partition == "test", "input_sha256": input_sha,
        "cells": {path.name: digest(path) for path in paths.values()},
    }


def evaluate_partition(directory, d1b, runs, binding, partition, input_path, reference=None):
    partition_path = directory / partition
    paths = expected_paths(partition_path)
    input_sha = digest(input_path)
    device = torch.device("cuda:0")
    expected_runtime = {(row["fold"], row["seed"]): {name: value for name, value in row.items() if name not in ("fold", "seed")}
                        for row in binding["runtime_by_run"]}
    partition_path.mkdir(parents=True, exist_ok=False)
    lock = partition_path / "run.intent.json"
    write_json(lock, {"input_sha256": input_sha, "started_at_utc": now()}, exclusive=True)
    for (fold, seed), run in runs.items():
        seed_everything(seed)
        runtime = evaluation_runtime(device)
        require(runtime == expected_runtime[fold, seed], "G4 CUDA runtime does not match D1b")
        dataset, excluded, original_sequences = make_dataset(d1b, run, partition)
        for method in METHODS:
            selected = method_config(PilotConfig(seed=seed, batch_size=32), method, d1b["selected_configs"])
            checkpoint = verify_file(run["methods"][method]["checkpoint"])
            model = load_method(method, selected, checkpoint, device).eval()
            for condition in CONDITIONS:
                key = fold, seed, method, condition
                path = paths[key]
                cell = {
                    "analysis_role": "post_hoc", "partition": partition, "fold": fold, "seed": seed, "method": method,
                    "condition": condition, "mask_seed": MASK_SEEDS[condition], "input_sha256": input_sha,
                    "checkpoint_sha256": run["methods"][method]["checkpoint"]["sha256"],
                    "selected_epoch": run["methods"][method]["selected_epoch"],
                    "sequences_before_windowing": original_sequences, "excluded_short_sequences": excluded,
                    "original_source": "d1b_sealed_scores" if reference is not None else "same_forward",
                }
                verify_motions(d1b)
                intent = path.with_suffix(".intent.json")
                write_json(intent, {**cell, "started_at_utc": now(), "windows_expected": len(dataset)}, exclusive=True)
                try:
                    dataset.windows_read = 0
                    require(digest(input_path) == input_sha, "Frozen G4 inputs changed")
                    rows, anchors = evaluate_cell(model, dataset, condition, device, partition == "validation")
                    same_mpjpe = average(rows, "original_mpjpe_window_mean")
                    parity = matched_scores(rows, reference[key], key) if reference is not None else None
                    counts = ("gaps_two_anchors", "gaps_left_anchor", "gaps_right_anchor", "gaps_no_anchors",
                              "anchored_gaps_nonzero_residual", "anchor_occurrences")
                    cell.update({name: int(value) for name, value in zip(counts, anchors[:6], strict=True)})
                    mean_residual = mean_or_none(anchors[6], anchors[5])
                    cell.update(
                        sequence_count=len(rows), windows=len(dataset),
                        mpjpe_windows=sum(row["mpjpe_windows"] for row in rows),
                        **{support: sum(row[support] for row in rows) for support in METRICS.values()},
                        **{metric + "_sequences": sum(row["original_" + metric] is not None for row in rows) for metric in METRICS},
                        **{f"{version}_{metric}": average(rows, f"{version}_{metric}")
                           for version, metric in product(("original", "projected"), METRICS)},
                        endpoint_residual_mean_norm=mean_residual,
                        endpoint_residual_mean_over_same_forward_mpjpe=(
                            mean_residual / same_mpjpe if mean_residual is not None and same_mpjpe else None
                        ),
                        same_forward_original_mpjpe_window_mean=same_mpjpe,
                    )
                    write_json(path, {"cell": cell, "sequences": rows, "parity": parity, "runtime": runtime})
                    print(f"{partition} fold={fold} seed={seed} {method}/{condition} complete", flush=True)
                except BaseException as error:
                    write_json(path.with_suffix(".failed.json"), {
                        **cell, "failed_at_utc": now(), "windows_read": dataset.windows_read,
                        "requires_review": partition == "test", "error": str(error),
                    }, exclusive=True)
                    raise
            del model
    complete = finished_receipt(partition_path, partition, input_sha)
    write_json(partition_path / "complete.json", complete, exclusive=True)


@torch.inference_mode()
def synthetic(device):
    mask = torch.tensor(
        [[1, 0, 0, 1, 1], [1, 1, 0, 0, 0], [0, 0, 1, 1, 1], [0, 0, 0, 0, 0], [1, 1, 0, 1, 1]],
        device=device, dtype=torch.float32,
    ).T[None, ..., None]
    visible = torch.zeros((1, 5, 5, 3), device=device)
    q = torch.zeros_like(visible)
    q[0, :, :, 0] = torch.tensor([[1, 8, 8, 4, 0], [0, 2, 8, 8, 8], [8, 8, 3, 0, 0],
                                 [8, 8, 8, 8, 8], [0, 2, 8, 4, 0]], device=device).T
    projected, diagnostics = project(q, visible, mask)
    expected = torch.tensor([[0, 6, 5, 0, 0], [0, 0, 6, 6, 6], [5, 5, 0, 0, 0],
                             [8, 8, 8, 8, 8], [0, 0, 5, 0, 0]], device=device, dtype=torch.float32).T
    torch.testing.assert_close(projected[0, :, :, 0], expected, atol=1e-6, rtol=0)
    require(torch.equal(projected[mask.bool().expand_as(projected)], visible[mask.bool().expand_as(visible)]),
            "Synthetic projection altered observations")
    require(diagnostics.cpu().tolist() == [2, 1, 1, 1, 4, 6, 16], "Synthetic anchor diagnostics differ")

    from external_baselines import SaitsCompletion
    from pilot import BiGRUCompletion, PatchTransformerCompletion, TransformerCompletion

    seed_everything(SEEDS[0])
    target = torch.randn(2, 128, 17, 3, device=device)
    mask = make_mask(2, 128, 17, "mixed", torch.Generator().manual_seed(MASK_SEEDS["mixed"])).to(device)
    replaced = torch.where(mask.bool(), target, torch.randn_like(target) + 57.0)
    for model_type in (BiGRUCompletion, TransformerCompletion, PatchTransformerCompletion, SaitsCompletion):
        model = model_type(128).to(device).eval()
        if hasattr(model, "output"):
            model.output.bias.fill_(0.125)
        if hasattr(model, "output_heads"):
            for head in model.output_heads:
                head.bias.fill_(0.125)
        native, original, projected, anchors = prediction(model, target, mask)
        alt_native, alt_original, alt_projected, _ = prediction(model, replaced, mask)
        require(torch.equal(native, model(target, mask)) and torch.equal(native, original)
                and torch.equal(native, alt_native) and torch.equal(original, alt_original)
                and torch.equal(projected, alt_projected),
                f"Synthetic original parity or missing-target isolation failed for {model_type.__name__}")
        require(anchors[4] > 0 and not torch.equal(original, projected), f"No active projection for {model_type.__name__}")
    print("G4 synthetic projection, mask isolation and original-forward parity passed for four methods", flush=True)


def summarize(directory, binding, freeze_path):
    cells = []
    groups_by_partition = defaultdict(set)
    rows_by_partition = defaultdict(lambda: defaultdict(dict))
    parity_total = {metric: {"max_relative_difference": 0.0, "positive": 0, "zero": 0, "empty": 0} for metric in METRICS}
    validation_receipt = read_json(directory / "validation/complete.json")
    partition_receipts = {"validation": validation_receipt}
    for partition in ("validation", "test"):
        path = directory / partition
        recorded = read_json(path / "complete.json")
        partition_receipts[partition] = recorded
        require(recorded == finished_receipt(path, partition, recorded["input_sha256"]), f"G4 {partition} receipt changed")
        for cell_path in expected_paths(path).values():
            run = read_json(cell_path)
            cell = run["cell"]
            cells.append(cell)
            fold, seed, method, condition = cell_key(cell)
            for row in run["sequences"]:
                name = row["sequence"]
                groups_by_partition[partition].add(choreography_group(name)[1])
                rows_by_partition[partition][method, fold, name][condition, seed] = row
            if partition == "test":
                for metric, audit in run["parity"].items():
                    total = parity_total[metric]
                    total["max_relative_difference"] = max(total["max_relative_difference"], audit["max_relative_difference"])
                    for category in ("positive", "zero", "empty"):
                        total[category] += audit[category]

    summaries = []
    for partition, nested in rows_by_partition.items():
        groups = {group: i for i, group in enumerate(sorted(groups_by_partition[partition]))}
        generator = np.random.default_rng(BOOTSTRAP_SEED)
        draws = generator.integers(len(groups), size=(REPETITIONS, len(groups)))
        multiplicity = np.stack([np.bincount(draw, minlength=len(groups)) for draw in draws])
        for method, (endpoint, conditions), (metric, support) in product(METHODS, ENDPOINTS.items(), METRICS.items()):
            by_sequence = defaultdict(list)
            original_names = set()
            original_fold_rows = 0
            counts = Counter()
            for (row_method, _, name), values in nested.items():
                if row_method != method:
                    continue
                original_names.add(name)
                original_fold_rows += 1
                required = [values.get(key) for key in product(conditions, SEEDS)]
                if any(row is None or row["original_" + metric] is None or row["projected_" + metric] is None for row in required):
                    continue
                by_sequence[name].append([average(required, version + "_" + metric) for version in ("original", "projected")])
                counts["fold_sequence_pairs"] += 1
                counts["windows"] += sum(row["windows"] for row in required)
                counts["mpjpe_windows"] += sum(row["mpjpe_windows"] for row in required)
                counts["metric_support"] += sum(row[support] for row in required)
            cluster_total = np.zeros((len(groups), 2))
            cluster_counts = np.zeros(len(groups), dtype=np.int64)
            for name, fold_values in sorted(by_sequence.items()):
                i = groups[choreography_group(name)[1]]
                cluster_total[i] += np.mean(fold_values, axis=0)
                cluster_counts[i] += 1
            original, projected = (cluster_total.sum(axis=0) / len(by_sequence)).tolist() if by_sequence else (None, None)
            delta, relative = None, None
            if original is not None:
                delta = original - projected
                relative = 100 * delta / original if original else None
            boot_count = multiplicity @ cluster_counts
            boot_total = multiplicity @ cluster_total
            valid_delta = boot_count > 0
            valid_relative = valid_delta & (boot_total[:, 0] > 0)
            boot_difference = boot_total[:, 0] - boot_total[:, 1]
            delta_ci = np.quantile(boot_difference / boot_count, (0.025, 0.975)).tolist() if valid_delta.all() else [None, None]
            relative_ci = (
                np.quantile(100 * boot_difference / boot_total[:, 0], (0.025, 0.975)).tolist() if valid_relative.all() else [None, None]
            )
            summaries.append({
                "analysis_role": "post_hoc", "partition": partition, "method": method, "scope": endpoint, "metric": metric,
                "original": original, "projected": projected, "absolute_improvement": delta, "relative_improvement_percent": relative,
                "absolute_ci_low": delta_ci[0], "absolute_ci_high": delta_ci[1],
                "relative_ci_low_percent": relative_ci[0], "relative_ci_high_percent": relative_ci[1],
                "absolute_valid_bootstraps": int(valid_delta.sum()), "relative_valid_bootstraps": int(valid_relative.sum()),
                "original_sequences": len(original_names), "included_sequences": len(by_sequence), "original_fold_sequence_pairs": original_fold_rows,
                "included_fold_sequence_pairs": counts["fold_sequence_pairs"], "included_groups": int((cluster_counts > 0).sum()),
                "included_windows": counts["windows"], "included_mpjpe_windows": counts["mpjpe_windows"],
                "metric_support": counts["metric_support"],
            })

    require((len(cells), len(summaries)) == (1200, 192), "Incomplete G4 publication coverage")
    publication = directory / "publication"
    publication.mkdir()
    outputs = {
        "g4_projection_cells_post_hoc.csv": cells,
        "g4_projection_summary_post_hoc.csv": summaries,
    }
    for name, data in outputs.items():
        write_csv(publication / name, data)
    provenance = {key: value for key, value in binding.items()
                  if key not in ("source_sha256", "runtime_by_run", "folds", "checkpoints")}
    for name in ("d1b_freeze", "d1b_sequence_scores", "d1b_cell_scores", "d1b_scores_manifest", "d1b_window_audit",
                 "metadata", "ignore_list"):
        provenance[name] = {"file": Path(binding[name]["path"]).name, "sha256": binding[name]["sha256"]}
    write_json(publication / "g4_projection_manifest_post_hoc.json", {
        **provenance, "g4_freeze_sha256": digest(freeze_path), "test_set_accessed_at_freeze": False,
        "source_sha256": binding["source_sha256"], "runtime": binding["runtime_by_run"][0],
        "folds": {fold: {**record["split"], "path": f"primary/fold{fold}.json"} for fold, record in binding["folds"].items()},
        "checkpoints": binding["checkpoints"], "d1b_parity_tolerance": PARITY_TOLERANCE, "d1b_same_forward_parity": parity_total,
        "partitions": {partition: {"test_set_accessed": receipt["test_set_accessed"], "paired_cells": len(receipt["cells"])}
                       for partition, receipt in partition_receipts.items()},
        "anomalous_transactions": [], "summary_rows": len(summaries),
        "bootstrap": {"seed": BOOTSTRAP_SEED, "repetitions": REPETITIONS, "quantiles": [0.025, 0.975],
                      "cluster": "genre/choreography", "draws_shared_within_partition": True},
        "aggregation": "window mean MPJPE, endpoint pooled EVJ; seeds then conditions then eligible folds then sequences",
        "output_sha256": {name: digest(publication / name) for name in outputs},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "validate", "test", "publish"))
    parser.add_argument("--d1b", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.stage == "synthetic":
        synthetic(torch.device("cuda:0"))
        return
    require(args.run is not None and args.d1b is not None, "--d1b and --run are required")
    d1b, runs, binding = evidence(args.d1b)
    directory = args.run
    freeze_path = directory / "g4_projection_freeze_post_hoc.json"
    input_path = directory / "validated_inputs.json"
    if args.stage == "validate":
        directory.mkdir(parents=True, exist_ok=True)
        write_json(input_path, binding, exclusive=True)
        synthetic(torch.device("cuda:0"))
        evaluate_partition(directory, d1b, runs, binding, "validation", input_path)
        return
    require(read_json(input_path) == binding, "Sources, checkpoints or runtime changed since validation began")
    validation = finished_receipt(directory / "validation", "validation", digest(input_path))
    receipt = directory / "validation/complete.json"
    require(read_json(receipt) == validation, "Validation completion receipt differs")
    freeze = {**binding, "validation_completion": file_record(receipt), "test_set_accessed": False}
    if args.stage == "test":
        write_json(freeze_path, freeze, exclusive=True)
        reference = frozen_scores(binding, runs)
        evaluate_partition(directory, d1b, runs, binding, "test", freeze_path, reference)
    if args.stage == "publish":
        require(read_json(freeze_path) == freeze, "Frozen G4 inputs differ")
        require(read_json(directory / "test/complete.json")["input_sha256"] == digest(freeze_path), "G4 test freeze differs")
        summarize(directory, binding, freeze_path)


if __name__ == "__main__":
    main()
