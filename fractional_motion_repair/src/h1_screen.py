"""Score the registered H1 inner-validation grid and apply its selection rule."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import product
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from bridge_ablation import CONDITIONS, MASK_SEEDS, TRAINING_SEEDS
from kernel_test import digest, now, read_json, write_json
from pilot import PilotConfig
from raw_suite import RawWindowDataset, evaluate_detailed


ANALYSIS_ROLE = "development"
REFERENCES = ("patch_transformer", "saits", "ecb_tgl")
CANDIDATES = {
    "patch_transformer_e": "patch_transformer",
    "saits_e": "saits",
    "patch_transformer_eb": "patch_transformer",
    "saits_eb": "saits",
}
METHODS = (*REFERENCES, *CANDIDATES)
SCOPES = {
    **{condition: (condition,) for condition in CONDITIONS},
    "L": ("limb60", "limb72", "limb84", "limb96"),
    "W": ("temporal32", "temporal48"),
}
METRICS = {
    "mpjpe_window_mean": "missing_points",
    "endpoint_velocity_jump_error": "endpoint_velocity_jump_points",
}
WINDOWS = 938
SEQUENCES = 150
FRAMES = 128
BATCH_SIZE = 32
SHA256 = re.compile(r"[0-9a-f]{64}")


def _canonical_hash(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _window_order(dataset: RawWindowDataset, allowed_sequence_indices: Iterable[int]) -> str:
    """Check the validation roster and window grid before fetching any motions."""
    indices = tuple(map(int, allowed_sequence_indices))
    if len(indices) != SEQUENCES or len(set(indices)) != SEQUENCES:
        raise ValueError("H1 requires the 150 registered fold-0 validation sequences")
    expected = []
    for index in indices:
        if not 0 <= index < len(dataset.lengths):
            raise ValueError(f"Invalid H1 validation sequence index {index}")
        last = int(dataset.lengths[index]) - FRAMES
        if last < 0:
            raise ValueError("H1 registered validation sequence is shorter than 128 frames")
        starts = list(range(0, last + 1, FRAMES))
        if starts[-1] != last:
            starts.append(last)
        expected.extend((index, start) for start in starts)
    if (
        dataset.frames != FRAMES or dataset.mode != "fixed"
        or len(expected) != WINDOWS or list(dataset.records) != expected
    ):
        raise ValueError("H1 dataset differs from the registered validation-only window order")
    return _canonical_hash(expected)


class _MaskAudit(nn.Module):
    """Capture the actual mask stream from the existing evaluator."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.windows = 0
        self.hash = hashlib.sha256()

    def forward(self, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if target.shape[1:] != (FRAMES, 17, 3):
            raise ValueError("H1 scoring requires the registered 128-frame COCO17 layout")
        bits = mask.detach().to(device="cpu", dtype=torch.bool)
        if bits.shape != (*target.shape[:3], 1) or bool(bits.flatten(1).all(dim=1).any()):
            raise ValueError("A scored H1 window has an invalid mask or no missing points")
        self.windows += len(target)
        self.hash.update(bits.numpy().tobytes())
        prediction = self.model(target, mask)
        if prediction.shape != target.shape or not bool(torch.isfinite(prediction).all()):
            raise FloatingPointError("Invalid H1 prediction")
        return prediction


def _sequence_records(rows: list[dict]) -> list[dict]:
    if len(rows) != SEQUENCES or len({row["sequence_index"] for row in rows}) != SEQUENCES:
        raise ValueError("Incomplete H1 validation sequence roster")
    for row in rows:
        if row["windows"] <= 0:
            raise ValueError("H1 sequence has no windows")
        for metric, support in METRICS.items():
            value = row[metric]
            if row[support] <= 0 or value is None or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid H1 sequence value or support for {metric}")
    if sum(row["windows"] for row in rows) != WINDOWS:
        raise ValueError("Incomplete H1 validation windows")
    return rows


def _support(rows: list[dict]) -> list[list[int]]:
    return [
        [row["sequence_index"], row["windows"], *(row[key] for key in METRICS.values())]
        for row in rows
    ]


def _identity(method: str, seed: int, condition: str) -> dict:
    return {
        "analysis_role": ANALYSIS_ROLE, "test_set_accessed": False, "fold": 0,
        "method": method, "seed": seed, "condition": condition, "mask_seed": MASK_SEEDS[condition],
    }


def score_model(
    model: nn.Module,
    dataset: RawWindowDataset,
    *,
    method: str,
    seed: int,
    device: torch.device,
    output_dir: Path,
    checkpoint_sha256: str,
    allowed_sequence_indices: Iterable[int],
) -> None:
    """Score ten conditions for one verified H1 checkpoint on inner validation only."""
    if method not in METHODS or seed not in TRAINING_SEEDS or not SHA256.fullmatch(checkpoint_sha256):
        raise ValueError("Unregistered H1 model, seed, or checkpoint digest")
    window_sha = _window_order(dataset, allowed_sequence_indices)
    expected_indices = set(index for index, _ in dataset.records)
    device = torch.device(device)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")
    config = PilotConfig(seed=seed, frames=FRAMES, batch_size=BATCH_SIZE)
    directory = output_dir / "cells"
    directory.mkdir(parents=True, exist_ok=True)
    model.eval()
    for condition in CONDITIONS:
        base = directory / f"{method}-{seed}-{condition}"
        receipt = base.with_suffix(".json")
        failure = base.with_suffix(".failure.json")
        if receipt.exists() or failure.exists():
            raise FileExistsError(f"H1 cell already ran: {base.name}")
        binding = {
            **_identity(method, seed, condition), "validation_window_order_sha256": window_sha,
            "checkpoint_sha256": checkpoint_sha256,
        }
        write_json(base.with_suffix(".intent.json"), {**binding, "started_at_utc": now()}, exclusive=True)
        try:
            audit = _MaskAudit(model)
            with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
                _, raw_rows = evaluate_detailed(audit, loader, dataset, condition, MASK_SEEDS[condition],
                                                device, config, extended_metrics=True)
            rows = _sequence_records([
                {key: row[key] for key in ("sequence_index", "windows", *METRICS, *METRICS.values())}
                for row in raw_rows
            ])
            if audit.windows != WINDOWS or {row["sequence_index"] for row in rows} != expected_indices:
                raise ValueError("H1 evaluation did not cover the fixed validation-only window roster")
            write_json(receipt, {
                **binding, "completed_at_utc": now(), "mask_sha256": audit.hash.hexdigest(),
                "validation_support_sha256": _canonical_hash(_support(rows)), "rows": rows,
            })
        except BaseException as error:
            write_json(failure, {**binding, "failed_at_utc": now(), "requires_review": True,
                                 "error": str(error)}, exclusive=True)
            raise
        print(f"H1 validation {method} seed={seed} {condition} completed", flush=True)


def _mean(values: Iterable[float]) -> float:
    items = tuple(values)
    return math.fsum(items) / len(items)


def select_candidate(scores: Mapping[str, Mapping[str, Mapping[str, float]]]) -> dict:
    """Apply EVJ eligibility, full-precision S, the registered tie order and go/no-go."""
    for method, scope, metric in product(METHODS, ("L", "W"), METRICS):
        if not math.isfinite(scores[method][scope][metric]) or scores[method][scope][metric] < 0:
            raise ValueError(f"Invalid H1 gate metric: {method}/{scope}/{metric}")
    eligibility = {
        method: {scope: scores[method][scope]["endpoint_velocity_jump_error"]
                        <= scores[reference][scope]["endpoint_velocity_jump_error"]
                 for scope in ("L", "W")}
        for method, reference in CANDIDATES.items()
    }
    eligible = [method for method in CANDIDATES if all(eligibility[method].values())]
    objective = {
        method: (scores[method]["L"]["mpjpe_window_mean"] + scores[method]["W"]["mpjpe_window_mean"]) / 2
        for method in METHODS
    }
    winner = min(eligible, key=objective.__getitem__) if eligible else None
    comparisons = {reference: objective[winner] < objective[reference] for reference in REFERENCES} if winner else {}
    go = bool(comparisons) and all(comparisons.values())
    return {
        "selected_method": winner,
        "decision": "go" if go else "no_go",
        "reason": "passed" if go else ("failed_reference_comparison" if winner else "no_evj_eligible_arm"),
        "objective_S": objective,
        "EVJ_eligibility": eligibility,
        "beats_reference": comparisons,
    }


def summarize_scores(output_dir: Path, publication_dir: Path) -> dict:
    """Release aggregate-only scores after checking all 210 paired validation receipts."""
    directory = output_dir / "cells"
    expected = {(method, seed, condition): directory / f"{method}-{seed}-{condition}.json"
                for method, seed, condition in product(METHODS, TRAINING_SEEDS, CONDITIONS)}
    receipts = {path for path in directory.glob("*.json") if not path.name.endswith(".intent.json")}
    if receipts != set(expected.values()):
        raise ValueError("H1 summary requires exactly 210 completed cells and no failed cells")
    by_cell = {}
    cell_hashes = {}
    support_by_condition = {}
    masks_by_condition = {}
    checkpoint_hashes = {}
    window_order = None
    sequence_indices = None
    for key, path in expected.items():
        method, seed, condition = key
        cell = read_json(path)
        intent = read_json(path.with_suffix(".intent.json"))
        identity = _identity(*key)
        binding = (*identity, "validation_window_order_sha256", "checkpoint_sha256")
        if (
            any(cell[k] != v for k, v in identity.items())
            or any(cell[k] != intent[k] for k in binding)
            or cell["completed_at_utc"] < intent["started_at_utc"]
            or not all(SHA256.fullmatch(cell[k])
                       for k in ("validation_window_order_sha256", "checkpoint_sha256", "mask_sha256"))
        ):
            raise ValueError(f"H1 receipt and intent disagree: {path.name}")
        rows = _sequence_records(cell["rows"])
        support_sha = _canonical_hash(_support(rows))
        roster = tuple(sorted(row["sequence_index"] for row in rows))
        if window_order is None:
            window_order = cell["validation_window_order_sha256"]
            sequence_indices = roster
        if (
            window_order != cell["validation_window_order_sha256"] or sequence_indices != roster
            or support_sha != cell["validation_support_sha256"]
            or support_by_condition.setdefault(condition, support_sha) != support_sha
            or masks_by_condition.setdefault(condition, cell["mask_sha256"]) != cell["mask_sha256"]
            or checkpoint_hashes.setdefault((method, seed), cell["checkpoint_sha256"]) != cell["checkpoint_sha256"]
        ):
            raise ValueError(f"H1 pairing, support or provenance mismatch: {path.name}")
        by_cell[key] = {row["sequence_index"]: row for row in rows}
        cell_hashes[path.name] = digest(path)
    assert sequence_indices is not None

    output = []
    pooled_scores = {}
    for method in METHODS:
        pooled_scores[method] = {}
        for scope, conditions in SCOPES.items():
            pooled_scores[method][scope] = {}
            for seed in (*TRAINING_SEEDS, None):
                seeds = TRAINING_SEEDS if seed is None else (seed,)
                for metric, support in METRICS.items():
                    value = _mean(
                        _mean(_mean(by_cell[method, registered_seed, condition][index][metric]
                                    for registered_seed in seeds)
                              for condition in conditions)
                        for index in sequence_indices
                    )
                    output.append({
                        "analysis_role": ANALYSIS_ROLE, "test_set_accessed": False, "fold": 0,
                        "method": method, "seed": "pooled" if seed is None else seed, "scope": scope,
                        "metric": metric, "value": value, "validation_sequences": SEQUENCES,
                        "window_evaluations": WINDOWS * len(conditions) * len(seeds),
                        "support_evaluations": sum(
                            by_cell[method, registered_seed, condition][index][support]
                            for registered_seed, condition, index in product(seeds, conditions, sequence_indices)
                        ),
                    })
                    if seed is None:
                        pooled_scores[method][scope][metric] = value

    gate = select_candidate(pooled_scores)
    publication_dir.mkdir(parents=True, exist_ok=True)
    summary = publication_dir / "h1_screen_post_hoc.csv"
    with summary.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    return {
        "analysis_role": ANALYSIS_ROLE, "test_set_accessed": False, "fold": 0,
        "screen_completed_cells": len(cell_hashes), "screen_rows": len(output),
        "validation_window_order_sha256": window_order,
        "validation_mask_sha256_by_condition": masks_by_condition,
        "validation_support_sha256_by_condition": support_by_condition,
        "screen_cell_receipt_sha256": cell_hashes,
        "screen_checkpoint_sha256_by_method_seed": {
            f"{method}/{seed}": sha for (method, seed), sha in checkpoint_hashes.items()
        },
        "screen_output_sha256": {summary.name: digest(summary)},
        "screen_pooled_L_W": {method: {scope: scores[scope] for scope in ("L", "W")}
                              for method, scores in pooled_scores.items()},
        "screen_gate": gate,
    }
