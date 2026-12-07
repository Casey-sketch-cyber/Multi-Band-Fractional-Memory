"""Select one prespecified T2.8 configuration per method from inner validation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path


FOLD = 0
SEED = 20261201
CONDITION = "mixed"
MASK_SEED = 20262201
VALIDATION_SEQUENCES = 150
VALIDATION_WINDOWS = 450
VALIDATION_SPLIT_SHA256 = "6dd3f6d8d50d1efb251983ca70b48500e16b02e87d28d17fcf8ff2f05ec2f09f"
PATIENCE = 10
NEURAL_METHODS = ("bigru", "transformer", "patch_transformer", "saits")
NEURAL_GRID = ((3e-4, 24), (3e-4, 100), (1e-3, 24), (1e-3, 100))
HANKEL_GRID = ((12, 2), (12, 4), (24, 2), (24, 4))
CANDIDATE_FIELDS = ("candidate_id", "learning_rate", "epochs", "patience", "hankel_window", "hankel_rank")
CSV_FIELDS = (
    "stage", "test_set_accessed", "fold", "seed", "condition", "mask_seed", "method",
    *CANDIDATE_FIELDS, "validation_sequences", "validation_windows", "split_sha256",
    "checkpoint_sha256", "trained_epochs", "selected_epoch", "history_sha256", "mpjpe_window_mean",
)
CANDIDATES = {
    method: tuple(
        {
            "candidate_id": f"lr{'3e-4' if lr == 3e-4 else '1e-3'}-e{epochs}",
            "learning_rate": lr,
            "epochs": epochs,
            "patience": PATIENCE,
            "hankel_window": None,
            "hankel_rank": None,
        }
        for lr, epochs in NEURAL_GRID
    )
    for method in NEURAL_METHODS
}
CANDIDATES["hankel"] = tuple(
    {
        "candidate_id": f"w{window}-r{rank}",
        "learning_rate": None,
        "epochs": None,
        "patience": None,
        "hankel_window": window,
        "hankel_rank": rank,
    }
    for window, rank in HANKEL_GRID
)


def validate_split(path: Path) -> str:
    data = path.read_bytes()
    checksum = hashlib.sha256(data).hexdigest()
    if checksum != VALIDATION_SPLIT_SHA256:
        raise ValueError("Split manifest differs from the archived fold-0 inner-validation manifest")
    split = json.loads(data)
    names = split["sequences"]["val"]
    if (
        split["fold"] != FOLD or split["split_seed"] != 20261112
        or split["fold_count"] != 5 or split["include_ignored"] is not False
        or len(names) != VALIDATION_SEQUENCES or len(names) != len(set(names))
    ):
        raise ValueError("Invalid archived fold-0 validation cohort")
    return checksum


def candidate_record(row: dict[str, str], config: dict, split_sha: str) -> dict:
    integers = {
        "fold": FOLD, "seed": SEED, "mask_seed": MASK_SEED,
        "validation_sequences": VALIDATION_SEQUENCES, "validation_windows": VALIDATION_WINDOWS,
    }
    if (
        row["stage"] != "inner_validation" or row["test_set_accessed"].lower() != "false"
        or row["condition"] != CONDITION or row["split_sha256"].lower() != split_sha
        or any(int(row[key]) != value for key, value in integers.items())
    ):
        raise ValueError("Candidate did not use the registered inner-validation cohort and mask")
    for key in CANDIDATE_FIELDS[1:]:
        expected = config[key]
        actual = row[key]
        if expected is None:
            if actual:
                raise ValueError(f"Unexpected {key} for this candidate")
        elif type(expected)(actual) != expected:
            raise ValueError(f"Candidate {key} differs from the registered grid")

    score = float(row["mpjpe_window_mean"])
    if not math.isfinite(score) or score < 0:
        raise ValueError("Candidate sequence-mean MPJPE must be finite and nonnegative")
    evidence = {
        "checkpoint_sha256": None, "trained_epochs": None, "selected_epoch": None, "history_sha256": None,
    }
    if config["epochs"] is None:
        if any(row[field] for field in evidence):
            raise ValueError("Hankel candidate must not include neural training evidence")
    else:
        epochs, selected = int(row["trained_epochs"]), int(row["selected_epoch"])
        checkpoint, history = row["checkpoint_sha256"].lower(), row["history_sha256"].lower()
        if (
            not 1 <= selected <= epochs <= config["epochs"]
            or not re.fullmatch(r"[0-9a-f]{64}", checkpoint)
            or not re.fullmatch(r"[0-9a-f]{64}", history)
        ):
            raise ValueError("Invalid checkpoint, history digest, or selected epoch")
        evidence.update(
            checkpoint_sha256=checkpoint, trained_epochs=epochs, selected_epoch=selected, history_sha256=history,
        )
    return {**config, **evidence, "mpjpe_window_mean": score}


def select(candidates_path: Path, split_manifest: Path) -> dict:
    split_sha = validate_split(split_manifest)
    data = candidates_path.read_bytes()
    reader = csv.DictReader(data.decode("utf-8").splitlines())
    columns = reader.fieldnames or ()
    if len(columns) != len(set(columns)) or not set(CSV_FIELDS).issubset(columns):
        raise ValueError("Candidate CSV has missing or duplicate columns")
    expected = {
        (method, config["candidate_id"]): config for method, configs in CANDIDATES.items() for config in configs
    }
    rows = {}
    for line, row in enumerate(reader, 2):
        key = row["method"], row["candidate_id"]
        if None in row or any(row[field] is None for field in CSV_FIELDS) or key not in expected or key in rows:
            raise ValueError(f"Unexpected, malformed, or duplicate candidate at line {line}")
        try:
            rows[key] = candidate_record(row, expected[key], split_sha)
        except ValueError as error:
            raise ValueError(f"{key[0]}/{key[1]} at line {line}: {error}") from error
    if rows.keys() != expected.keys():
        raise ValueError(f"Incomplete registered grid: {len(rows)} of {len(expected)} candidates")
    # min preserves the first candidate in the declared order on an exact tie.
    winners = {
        method: min(
            (rows[method, config["candidate_id"]] for config in configs),
            key=lambda row: row["mpjpe_window_mean"],
        )
        for method, configs in CANDIDATES.items()
    }
    return {
        "stage": "inner_validation_grid_selection",
        "test_set_accessed": False, "fold": FOLD, "seed": SEED, "condition": CONDITION,
        "mask_seed": MASK_SEED, "validation_sequences": VALIDATION_SEQUENCES,
        "validation_windows": VALIDATION_WINDOWS, "split_sha256": split_sha,
        "metric": "mpjpe_window_mean",
        "selection_rule": "Minimum unrounded mixed sequence-mean MPJPE; exact ties use declared candidate order",
        "candidate_rows": len(rows), "candidates_sha256": hashlib.sha256(data).hexdigest(),
        "winners": winners,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() in {args.candidates.resolve(), args.split_manifest.resolve()}:
        parser.error("--out must differ from both input paths")
    report = select(args.candidates, args.split_manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
