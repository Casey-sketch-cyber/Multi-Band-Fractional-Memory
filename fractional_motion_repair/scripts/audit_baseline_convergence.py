"""Audit registered baseline convergence using only inner-validation run evidence."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from statistics import median

from collect_baseline_review import (
    FOLDS, MANIFEST_NAME as REVIEW_MANIFEST, TABLE_NAME as REVIEW_TABLE, TRAINING_SEEDS,
    check_run, digest, json_evidence, known_sources, verify_grid,
)
from select_baseline_grid import CANDIDATES, FOLD, NEURAL_METHODS, SEED, select


HISTORY_CSV = "baseline_training_histories.csv"
CONVERGENCE_CSV = "baseline_convergence.csv"
CONVERGENCE_MANIFEST = "baseline_convergence_manifest.json"
STAGE = "revision_baseline_inner_validation_convergence"
LOOKBACK = 10
G_THRESHOLD = 0.01
HISTORY_FIELDS = (
    "method", "candidate_id", "fold", "seed", "epoch", "train_loss", "val_mpjpe", "history_sha256", "phase",
)
CONVERGENCE_FIELDS = (
    "method", "candidate_id", "fold", "seed", "T", "epoch_cap", "hit_cap", "b_T_minus_10", "b_T", "g",
    "checkpoint_sha256", "history_sha256", "split_sha256",
)
SELECTED_KEYS = tuple(product(FOLDS, TRAINING_SEEDS, NEURAL_METHODS))


def reviewed_runs(path: Path) -> dict:
    rows = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = int(row["fold"]), int(row["seed"]), row["method"]
            if key in rows or row["stage"] != "inner_validation" or row["test_set_accessed"] != "False":
                raise ValueError(f"Duplicate run or incorrect review phase: {key}")
            rows[key] = row
    if rows.keys() != set(SELECTED_KEYS):
        raise ValueError("The prior review lacks the registered 60 selected runs")
    return rows


def training_history(directory: Path, method: str, history_sha: str) -> list[dict]:
    name = "saits_history_state.json" if method == "saits" else f"{method}_history.json"
    data, actual_sha = json_evidence(directory / name)
    if actual_sha != history_sha:
        raise ValueError(f"History changed during the audit: {directory}")
    history = data["history"] if method == "saits" else data
    if any(
        type(point["epoch"]) is not int
        or any(type(point[field]) not in (float, int) for field in ("train_loss", "val_mpjpe"))
        for point in history
    ):
        raise ValueError(f"Non-numeric epoch evidence: {directory}")
    return history


def history_rows(identity: dict, history: list[dict], history_sha: str, phase: str) -> list[dict]:
    return [
        {
            **identity, **{field: point[field] for field in ("epoch", "train_loss", "val_mpjpe")},
            "history_sha256": history_sha, "phase": phase,
        }
        for point in history
    ]


def convergence_row(identity: dict, history: list[dict], epoch_cap: int, evidence: dict) -> dict:
    if len(history) <= LOOKBACK:
        raise ValueError(f"Too few epochs to compute the registered convergence statistic: {identity}")
    best_before = min(row["val_mpjpe"] for row in history[:-LOOKBACK])
    best_final = min(row["val_mpjpe"] for row in history)
    if best_final <= 0:
        raise ValueError(f"Convergence gain requires a positive best MPJPE: {identity}")
    return {
        **identity, "T": len(history), "epoch_cap": epoch_cap, "hit_cap": len(history) == epoch_cap,
        "b_T_minus_10": best_before, "b_T": best_final, "g": (best_before - best_final) / best_final,
        **{key: evidence[key] for key in ("checkpoint_sha256", "history_sha256", "split_sha256")},
    }


def prior_convergence_sha(directory: Path, review_sha: str, selection: str, grid: str) -> str:
    prior, sha = json_evidence(directory / CONVERGENCE_MANIFEST)
    expected = {
        "stage": STAGE, "test_set_accessed": False, "selected_epoch_cap": 100,
        "selected_training_rows": len(SELECTED_KEYS), "selection_sha256": selection, "grid_sha256": grid,
        "baseline_review_manifest_sha256": review_sha, "g_threshold": G_THRESHOLD,
        "decision": "retrain_all_neural_cap300", "history_csv_sha256": digest(directory / HISTORY_CSV),
        "convergence_csv_sha256": digest(directory / CONVERGENCE_CSV),
    }
    if any(prior[key] != value for key, value in expected.items()) or prior["test_set_accessed"] is not False:
        raise ValueError("Cap-100 convergence receipt does not authorize the registered cap-300 retraining")
    return sha


def audit(args: argparse.Namespace) -> dict:
    review, review_sha = json_evidence(args.review_dir / REVIEW_MANIFEST)
    reviewed_csv = args.review_dir / REVIEW_TABLE
    if (
        review["stage"] != "revision_baseline_inner_validation_review" or review["test_set_accessed"] is not False
        or review["selected_training_rows"] != len(SELECTED_KEYS)
        or review["selected_training_csv_sha256"] != digest(reviewed_csv)
    ):
        raise ValueError("Previous review manifest or selected-run aggregate differs")
    prior_runs = reviewed_runs(reviewed_csv)

    grid_path = args.grid_dir / "baseline_grid.csv"
    fold_paths = {fold: args.splits_dir / f"fold{fold}.json" for fold in FOLDS}
    splits = {fold: json_evidence(path) for fold, path in fold_paths.items()}
    if any(
        split["fold"] != fold or split["split_seed"] != 20261112
        or split["fold_count"] != len(FOLDS) or split["include_ignored"] is not False
        for fold, (split, _) in splits.items()
    ):
        raise ValueError("Expected the primary five-fold split manifests")

    selection, selection_sha = json_evidence(args.selection)
    if (
        selection_sha != review["selection_sha256"] or selection != select(grid_path, fold_paths[FOLD])
        or selection["candidates_sha256"] != review["grid_sha256"]
    ):
        raise ValueError("The reviewed selection or registered grid differs")
    sources = known_sources(args.source_dir)
    if sources != review["training_source_sha256"]:
        raise ValueError("Original training source hashes differ from the reviewed snapshot")
    grid_evidence_sha = verify_grid(args.grid_dir, grid_path, splits[FOLD][0], sources, review["registration_sha256"])
    if grid_evidence_sha != review["grid_candidate_results_sha256"]:
        raise ValueError("Candidate evidence differs from the prior review")

    cap = args.selected_epoch_cap
    convergence_sha = None
    selected_sources = sources
    if cap == 300:
        convergence_sha = prior_convergence_sha(
            args.prior_convergence_dir, review_sha, selection_sha, review["grid_sha256"],
        )
        if args.selected_source_dir is not None:
            selected_sources = known_sources(args.selected_source_dir)

    histories = []
    grid_histories = {}
    for method in NEURAL_METHODS:
        for config in CANDIDATES[method]:
            candidate_id = config["candidate_id"]
            directory = args.grid_dir / "candidates" / method / candidate_id
            grid_result, _ = json_evidence(directory / "candidate_result.json")
            history_sha = grid_result["row"]["history_sha256"]
            identity = {"method": method, "candidate_id": candidate_id, "fold": FOLD, "seed": SEED}
            histories.extend(history_rows(identity, training_history(directory, method, history_sha), history_sha, "grid"))
            grid_histories[method, candidate_id] = history_sha

    stats = []
    matching_grid_histories = 0
    for fold, seed, method in SELECTED_KEYS:
        winner = selection["winners"][method]
        if (winner["learning_rate"], winner["epochs"], winner["patience"]) != (3e-4, 100, 10):
            raise ValueError(f"Unexpected reviewed winner settings for {method}")
        config = {**winner, "epochs": cap}
        identity = {"method": method, "candidate_id": config["candidate_id"], "fold": fold, "seed": seed}
        directory = args.selected_dir / f"fold{fold}" / f"seed{seed}" / method
        split, split_sha = splits[fold]
        evidence = check_run(directory, method, config, fold, seed, split, selected_sources, selection_sha)
        prior = prior_runs[fold, seed, method]
        if evidence["split_sha256"] != split_sha or prior["split_sha256"] != split_sha:
            raise ValueError(f"Split differs from the reviewed primary fold: {identity}")

        if cap == 100:
            expected = {**identity, "epoch_cap": cap, "learning_rate": config["learning_rate"], "patience": 10, **evidence}
            if any(prior[key] != str(value) for key, value in expected.items()):
                raise ValueError(f"Selected run differs from the prior review: {identity}")
        else:
            for file, field in (
                ("training_complete.json", "training_complete_sha256"),
                (f"{method}_training_manifest.json", "training_manifest_sha256"),
            ):
                record, record_sha = json_evidence(directory / file)
                if record_sha != evidence[field] or record["convergence_sha256"] != convergence_sha:
                    raise ValueError(f"Cap-300 training differs from the registered convergence receipt: {identity}")

        history_sha = evidence["history_sha256"]
        history = training_history(directory, method, history_sha)
        histories.extend(history_rows(identity, history, history_sha, "selected"))
        stats.append(convergence_row(identity, history, cap, evidence))
        if (fold, seed) == (FOLD, SEED) and history_sha == grid_histories[method, config["candidate_id"]]:
            matching_grid_histories += 1

    methods = {}
    for method in NEURAL_METHODS:
        rows = [row for row in stats if row["method"] == method]
        methods[method] = {"runs": len(rows), "hit_cap": sum(row["hit_cap"] for row in rows),
                           "median_g": median(row["g"] for row in rows)}
    if cap == 300:
        decision = "review_selected_cap300"
    elif any(summary["median_g"] > G_THRESHOLD for summary in methods.values()):
        decision = "retrain_all_neural_cap300"
    else:
        decision = "retain_selected_cap100"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.out_dir / HISTORY_CSV
    convergence_path = args.out_dir / CONVERGENCE_CSV
    manifest_path = args.out_dir / CONVERGENCE_MANIFEST
    if any(path.exists() for path in (history_path, convergence_path, manifest_path)):
        raise FileExistsError("Convergence evidence already exists in the output directory")
    for path, fields, rows in (
        (history_path, HISTORY_FIELDS, histories), (convergence_path, CONVERGENCE_FIELDS, stats),
    ):
        with path.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    manifest = {
        "stage": STAGE,
        "test_set_accessed": False,
        "selected_epoch_cap": cap,
        "selected_training_rows": len(stats),
        "neural_grid_histories": len(grid_histories),
        "grid_and_selected_matching_histories": matching_grid_histories,
        "history_epoch_rows": len(histories),
        "lookback_epochs": LOOKBACK,
        "g_threshold": G_THRESHOLD,
        "methods": methods,
        "decision": decision,
        "selection_sha256": selection_sha,
        "grid_sha256": review["grid_sha256"],
        "grid_candidate_results_sha256": grid_evidence_sha,
        "baseline_review_manifest_sha256": review_sha,
        "prior_convergence_manifest_sha256": convergence_sha,
        "grid_training_source_sha256": sources,
        "selected_training_source_sha256": selected_sources,
        "split_sha256": {str(fold): splits[fold][1] for fold in FOLDS},
        "history_csv_sha256": digest(history_path),
        "convergence_csv_sha256": digest(convergence_path),
        "auditor_sha256": digest(Path(__file__)),
        "history_metric": "Point-weighted inner-validation mixed MPJPE at each epoch",
        "history_phase": "Grid and selected rows retain their separate provenance even if their histories match",
    }
    with manifest_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grid-dir", "selection", "selected-dir", "splits-dir", "source-dir", "review-dir", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--selected-epoch-cap", type=int, choices=(100, 300), default=100)
    parser.add_argument("--selected-source-dir", type=Path, help="Source snapshot for the cap-300 retraining if it differs")
    parser.add_argument("--prior-convergence-dir", type=Path, help="Verified cap-100 convergence evidence for cap 300")
    args = parser.parse_args()
    if args.selected_epoch_cap == 300 and args.prior_convergence_dir is None:
        parser.error("--prior-convergence-dir is required for cap 300")
    if args.selected_epoch_cap == 100 and (args.prior_convergence_dir or args.selected_source_dir):
        parser.error("--prior-convergence-dir and --selected-source-dir apply only to cap 300")
    result = audit(args)
    print(json.dumps({"methods": result["methods"], "decision": result["decision"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
