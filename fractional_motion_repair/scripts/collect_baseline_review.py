"""Audit the registered T2.8 grid and selected runs without loading motion data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path, PurePosixPath

import select_baseline_grid
from select_baseline_grid import (
    CANDIDATES, CONDITION, CSV_FIELDS, FOLD, NEURAL_METHODS, SEED, select,
)


FOLDS = range(5)
TRAINING_SEEDS = (20261201, 20261202, 20261203)
SPLIT_MANIFEST = "revision_split_manifest.json"
VALIDATION_STAGE = "revision_baseline_inner_validation"
REGISTRATION = "T2.8 基线复审调参预登记"
FIXED_SETTINGS = {
    "frames": 128, "batch_size": 16, "weight_decay": 1e-4,
    "hankel_window": 12, "hankel_rank": 4, "position_weight": 1.0,
    "velocity_weight": 0.15, "bone_weight": 0.10,
}
TABLE_NAME = "baseline_selected_validation.csv"
MANIFEST_NAME = "baseline_review_manifest.json"


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def json_evidence(path: Path):
    content = path.read_bytes()
    return json.loads(content), hashlib.sha256(content).hexdigest()


def known_sources(source_dir: Path) -> dict[str, str]:
    sources = {
        path.name: digest(path) for path in sorted(source_dir.glob("*.py"))
        if path.name != Path(__file__).name
    }
    if sources.get("select_baseline_grid.py") != digest(Path(select_baseline_grid.__file__)):
        raise ValueError("The loaded selector differs from the training source snapshot")
    return sources


def check_epoch_history(history: list[dict], cap: int, patience: int) -> dict:
    # Mirror baseline_train's per-epoch point-weighted MPJPE rule.
    if not isinstance(history, list) or not 1 <= len(history) <= cap:
        raise ValueError("Invalid training history length")
    best = None
    stale = 0
    for epoch, row in enumerate(history, start=1):
        score = row["val_mpjpe"]
        if row["epoch"] != epoch or any(
            not math.isfinite(row[name]) or row[name] < 0 for name in ("train_loss", "val_mpjpe")
        ):
            raise ValueError("Nonfinite training or invalid epoch history")
        if best is None or score < best["val_mpjpe"] - 1e-6:
            best, stale = row, 0
        else:
            stale += 1
        if stale >= patience and epoch != len(history):
            raise ValueError("Training continued after the registered early stop")
    if len(history) < cap and stale != patience:
        raise ValueError("Training ended before its cap without reaching early stopping")
    return best


def check_run(
    directory: Path, method: str, config: dict, fold: int, seed: int,
    split: dict, sources: dict, selection_sha: str | None,
) -> dict:
    state, state_sha = json_evidence(directory / "training_complete.json")
    manifest, manifest_sha = json_evidence(directory / f"{method}_training_manifest.json")
    saved_split, split_sha = json_evidence(directory / SPLIT_MANIFEST)
    expected_config = {
        **FIXED_SETTINGS, "seed": seed,
        "learning_rate": config["learning_rate"], "epochs": config["epochs"],
    }
    expected_common = {
        "fold": fold, "seed": seed, "test_set_accessed": False,
        "candidate_id": config["candidate_id"], "selection_sha256": selection_sha,
        "patience": config["patience"], "config": expected_config, "source_sha256": sources,
    }
    for record in (state, manifest):
        if any(record[key] != value for key, value in expected_common.items()):
            raise ValueError(f"Registered settings or source hashes differ in {directory}")
        if record["test_set_accessed"] is not False:
            raise ValueError("Unexpected test set access in training evidence")
    if (
        set(state["methods"]) != {method} or saved_split != split
        or manifest["stage"] != VALIDATION_STAGE or manifest["validation_condition"] != CONDITION
        or manifest["validation_mask_seed"] != seed + 1000
        or manifest["training_runtime"] != state["training_runtime"] or manifest["amp"] != state["amp"]
    ):
        raise ValueError(f"Training manifest or split evidence differs in {directory}")

    file = "saits_history_state.json" if method == "saits" else f"{method}_history.json"
    history, history_sha = json_evidence(directory / file)
    if method == "saits":
        history = history["history"]
    best = check_epoch_history(history, config["epochs"], config["patience"])
    selected = state["methods"][method]
    checkpoint = directory / f"{method}_best.pt"
    checkpoint_sha = digest(checkpoint)
    # Local paths may differ after archiving. Only open the expected file in the run directory.
    recorded_path = PurePosixPath(selected["checkpoint"]["path"].replace("\\", "/"))
    if (
        recorded_path.parts[-3:] != (*directory.parts[-2:], checkpoint.name)
        or selected["checkpoint"]["sha256"] != checkpoint_sha
        or selected["history_sha256"] != history_sha
        or selected["trained_epochs"] != len(history)
        or selected["selected_epoch"] != best["epoch"]
        or selected["inner_val_mpjpe"] != best["val_mpjpe"]
    ):
        raise ValueError(f"Checkpoint, best epoch, or history evidence differs in {directory}")
    return {
        "trained_epochs": len(history), "selected_epoch": best["epoch"],
        "inner_val_mpjpe": best["val_mpjpe"],
        "checkpoint_sha256": checkpoint_sha, "history_sha256": history_sha,
        "training_manifest_sha256": manifest_sha, "training_complete_sha256": state_sha,
        "split_sha256": split_sha,
    }


def verify_grid(
    grid_dir: Path, candidates_path: Path, split: dict, sources: dict, registration_sha: str,
) -> str:
    evidence = hashlib.sha256()
    with candidates_path.open(encoding="utf-8", newline="") as handle:
        rows = {(r["method"], r["candidate_id"]): r for r in csv.DictReader(handle)}
    for method, configs in CANDIDATES.items():
        for config in configs:
            key = method, config["candidate_id"]
            directory = grid_dir / "candidates" / method / config["candidate_id"]
            candidate, candidate_sha = json_evidence(directory / "candidate_result.json")
            evidence.update(bytes.fromhex(candidate_sha))
            row = candidate["row"]
            formatted = {name: "" if row[name] is None else str(row[name]) for name in CSV_FIELDS}
            if (
                candidate["registration_sha256"] != registration_sha or set(row) != set(CSV_FIELDS)
                or any(rows[key][name] != formatted[name] for name in CSV_FIELDS)
            ):
                raise ValueError(f"Grid aggregate differs from candidate {method}/{config['candidate_id']}")
            if method in NEURAL_METHODS:
                training = check_run(directory, method, config, FOLD, SEED, split, sources, None)
                for field in ("trained_epochs", "selected_epoch", "checkpoint_sha256", "history_sha256", "split_sha256"):
                    if row[field] != training[field]:
                        raise ValueError(f"Grid training evidence differs for {method}/{config['candidate_id']}")
            elif json_evidence(directory / SPLIT_MANIFEST)[0] != split:
                raise ValueError("Hankel candidate split differs from the registered fold")
    return evidence.hexdigest()


def collect(
    grid_dir: Path, selection: Path, selected_dir: Path, splits_dir: Path,
    source_dir: Path, decisions: Path, out_dir: Path,
) -> None:
    registration = decisions.read_bytes()
    if REGISTRATION not in registration.decode("utf-8-sig"):
        raise ValueError("The supplied DECISIONS file does not contain preregistration")
    registration_sha = hashlib.sha256(registration).hexdigest()
    candidates_path = grid_dir / "baseline_grid.csv"
    selected_configs, selection_sha = json_evidence(selection)
    if selected_configs != select(candidates_path, splits_dir / "fold0.json"):
        raise ValueError("Saved selection differs from the preregistered grid winner calculation")
    sources = known_sources(source_dir)
    splits = {fold: json_evidence(splits_dir / f"fold{fold}.json")[0] for fold in FOLDS}
    if any(
        split["fold"] != fold or split["split_seed"] != 20261112
        or split["fold_count"] != len(FOLDS) or split["include_ignored"] is not False
        for fold, split in splits.items()
    ):
        raise ValueError("Expected the primary five-fold split manifests")
    grid_evidence_sha = verify_grid(grid_dir, candidates_path, splits[FOLD], sources, registration_sha)

    rows = []
    for fold, seed, method in product(FOLDS, TRAINING_SEEDS, NEURAL_METHODS):
        config = selected_configs["winners"][method]
        directory = selected_dir / f"fold{fold}" / f"seed{seed}" / method
        record = check_run(directory, method, config, fold, seed, splits[fold], sources, selection_sha)
        rows.append({
            "stage": "inner_validation", "test_set_accessed": False,
            "method": method, "fold": fold, "seed": seed,
            "condition": CONDITION, "mask_seed": seed + 1000,
            "candidate_id": config["candidate_id"], "learning_rate": config["learning_rate"],
            "epoch_cap": config["epochs"], "patience": config["patience"],
            "validation_sequences": len(splits[fold]["sequences"]["val"]),
            **record,
        })

    output = out_dir / TABLE_NAME
    manifest_path = out_dir / MANIFEST_NAME
    if output.exists() or manifest_path.exists():
        raise FileExistsError("Review evidence already exists in the output directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "stage": "revision_baseline_inner_validation_review",
        "test_set_accessed": False,
        "grid_trials": selected_configs["candidate_rows"],
        "grid_neural_checkpoints_verified": sum(len(CANDIDATES[name]) for name in NEURAL_METHODS),
        "grid_candidate_results_sha256": grid_evidence_sha,
        "grid_sha256": selected_configs["candidates_sha256"],
        "selection_sha256": selection_sha,
        "registration_sha256": registration_sha,
        "training_source_sha256": sources,
        "collector_sha256": digest(Path(__file__)),
        "selected_training_rows": len(rows), "selected_training_csv_sha256": digest(output),
        "folds": list(FOLDS), "training_seeds": list(TRAINING_SEEDS),
        "selected_training_methods": list(NEURAL_METHODS),
        "grid_selection_metric": "Complete-precision sequence-equal mpjpe_window_mean on the registered mixed cohort",
        "selected_training_metric": "Point-weighted mixed MPJPE of the inner-validation checkpoint chosen with a 1e-6 improvement threshold",
        "winner_configurations": {
            method: {key: config[key] for key in CANDIDATES[method][0]}
            for method, config in selected_configs["winners"].items()
        },
    }
    with manifest_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grid-dir", "selection", "selected-dir", "splits-dir", "source-dir", "decisions", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    collect(args.grid_dir, args.selection, args.selected_dir, args.splits_dir,
            args.source_dir, args.decisions, args.out_dir)


if __name__ == "__main__":
    main()
