"""Verify the preregistered inner-validation decision for baseline retraining."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

from select_baseline_grid import NEURAL_METHODS


CAP100 = 100
CAP300 = 300
THRESHOLD = 0.01
RETRAIN = "retrain_all_neural_cap300"
RETAIN = "retain_selected_cap100"
REVIEW_300 = "review_selected_cap300"
FOLDS = tuple(range(5))
SEEDS = (20261201, 20261202, 20261203)
RUNS = set(product(NEURAL_METHODS, FOLDS, SEEDS))


def record(path: Path) -> dict[str, str]:
    path = path.resolve(strict=True)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def run_key(row: dict) -> tuple[str, int, int]:
    return row["method"], int(row["fold"]), int(row["seed"])


def verify_convergence(
    directory: Path, review_dir: Path, selection_sha256: str, grid_sha256: str, *,
    cap: int = CAP100, prior_sha256: str | None = None,
) -> dict:
    """Match the published audits and recompute g and its between-run medians."""
    if (cap, prior_sha256 is None) not in ((CAP100, True), (CAP300, False)):
        raise ValueError("The 300-epoch review must reference its 100-epoch decision")
    paths = {
        "receipt": directory / "baseline_convergence_manifest.json",
        "training_histories": directory / "baseline_training_histories.csv",
        "convergence": directory / "baseline_convergence.csv",
        "review_manifest": review_dir / "baseline_review_manifest.json",
        "review_training": review_dir / "baseline_selected_validation.csv",
    }
    artifacts = {name: record(path) for name, path in paths.items()}
    receipt = json.loads(paths["receipt"].read_bytes())
    review = json.loads(paths["review_manifest"].read_bytes())
    if (
        receipt["stage"] != "revision_baseline_inner_validation_convergence"
        or review["stage"] != "revision_baseline_inner_validation_review"
        or receipt["test_set_accessed"] is not False or review["test_set_accessed"] is not False
        or receipt["selected_epoch_cap"] != cap
        or receipt.get("prior_convergence_manifest_sha256") != prior_sha256
        or receipt["g_threshold"] != THRESHOLD
        or any(item["selected_training_rows"] != len(RUNS) for item in (receipt, review))
        or any(item["selection_sha256"] != selection_sha256 or item["grid_sha256"] != grid_sha256
               for item in (receipt, review))
        or receipt["baseline_review_manifest_sha256"] != artifacts["review_manifest"]["sha256"]
        or receipt["history_csv_sha256"] != artifacts["training_histories"]["sha256"]
        or receipt["convergence_csv_sha256"] != artifacts["convergence"]["sha256"]
        or review["selected_training_csv_sha256"] != artifacts["review_training"]["sha256"]
    ):
        raise ValueError("Convergence receipt differs from the registered inner-validation evidence")

    convergence = rows(paths["convergence"])
    reviewed = {run_key(row): row for row in rows(paths["review_training"])}
    history = defaultdict(list)
    for row in rows(paths["training_histories"]):
        if row["phase"] == "selected":
            history[run_key(row)].append(row)
        elif row["phase"] != "grid":
            raise ValueError("Unexpected phase in the convergence history")
    if len(convergence) != len(RUNS) or {run_key(row) for row in convergence} != RUNS or history.keys() != RUNS or reviewed.keys() != RUNS:
        raise ValueError("Convergence evidence must cover the 60 selected fold, seed and method runs")

    gains = defaultdict(list)
    hit_cap = dict.fromkeys(NEURAL_METHODS, 0)
    for row in convergence:
        key = run_key(row)
        method = key[0]
        actual = int(row["T"])
        selected = reviewed[key]
        epochs = history[key]
        if (
            int(row["epoch_cap"]) != cap or not 10 < actual <= cap
            or row["hit_cap"] != str(actual == cap)
            or [int(epoch["epoch"]) for epoch in epochs] != list(range(1, actual + 1))
            or selected["test_set_accessed"].lower() != "false"
            or any(row[k] != selected[k] for k in ("candidate_id", "split_sha256"))
            or any(epoch["history_sha256"] != row["history_sha256"] or epoch["candidate_id"] != row["candidate_id"]
                   for epoch in epochs)
            or (cap == CAP100 and (int(selected["trained_epochs"]) != actual
                                  or any(row[k] != selected[k] for k in ("checkpoint_sha256", "history_sha256"))))
        ):
            raise ValueError(f"Invalid training linkage in convergence evidence for {key}")
        scores = [float(epoch["val_mpjpe"]) for epoch in epochs]
        if any(not math.isfinite(score) or score <= 0 for score in scores):
            raise ValueError(f"Invalid validation MPJPE in convergence evidence for {key}")
        early, best = min(scores[:-10]), min(scores)
        gain = (early - best) / best
        if not all(math.isclose(float(row[name]), value, rel_tol=1e-12, abs_tol=1e-14)
                   for name, value in (("b_T_minus_10", early), ("b_T", best), ("g", gain))):
            raise ValueError(f"Convergence calculation differs for {key}")
        gains[method].append(gain)
        hit_cap[method] += actual == cap

    summaries = {method: {"runs": len(values), "hit_cap": hit_cap[method], "median_g": median(values)}
                 for method, values in gains.items()}
    if receipt["methods"] != summaries:
        raise ValueError("Convergence medians differ from the registered calculation")
    decision = REVIEW_300 if cap == CAP300 else (
        RETRAIN if any(row["median_g"] > THRESHOLD for row in summaries.values()) else RETAIN
    )
    if receipt["decision"] != decision:
        raise ValueError("Convergence decision differs from the preregistered 1% rule")
    return {"decision": decision, "cap": cap, "artifacts": artifacts,
            "runs": {run_key(row): row for row in convergence}}


def effective_configs(winners: dict, *, cap: int) -> dict:
    """Keep the registered winner identity and extend only the neural epoch cap."""
    if cap == CAP100:
        return winners
    if cap != CAP300 or any(
        (winners[name]["epochs"], winners[name]["learning_rate"], winners[name]["patience"]) != (CAP100, 3e-4, 10)
        for name in NEURAL_METHODS
    ):
        raise ValueError("The 300-epoch amendment applies to the reviewed neural winners only")
    return {name: {**winner, "epochs": CAP300} if name in NEURAL_METHODS else winner
            for name, winner in winners.items()}
