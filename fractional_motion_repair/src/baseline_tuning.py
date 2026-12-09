"""Run the registered baseline grid and selected training on inner folds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from contextlib import contextmanager
from dataclasses import replace
from itertools import product
from pathlib import Path

from baseline_convergence_gate import CAP300, RETRAIN, effective_configs, verify_convergence
from select_baseline_grid import (
    CANDIDATES, CONDITION, CSV_FIELDS, FOLD, MASK_SEED, NEURAL_METHODS, SEED,
    VALIDATION_SPLIT_SHA256, candidate_record, select,
)


REGISTRATION = "T2.8 基线复审调参预登记"
CONVERGENCE_REGISTRATION = "基线收敛检查，先于测试批准登记"
JOBS = tuple((method, config) for method, configs in CANDIDATES.items() for config in configs)


def registration(path: Path, marker: str = REGISTRATION) -> str:
    data = path.read_bytes()
    if marker not in data.decode("utf-8-sig"):
        raise ValueError("DECISIONS does not contain the registered baseline rule")
    return hashlib.sha256(data).hexdigest()


def require_registered_split(split: dict) -> None:
    data = (json.dumps(split, indent=2) + "\n").encode("utf-8")
    if hashlib.sha256(data).hexdigest() != VALIDATION_SPLIT_SHA256:
        raise ValueError("The current data do not reproduce the registered fold-0 split")


@contextmanager
def reserve(directory: Path):
    directory.parent.mkdir(parents=True, exist_ok=True)
    lock = directory.with_name(directory.name + ".lock")
    lock.mkdir()
    try:
        yield
    finally:
        lock.rmdir()


def verified_training(
    directory: Path, method: str, config: dict, fold: int, seed: int,
    split: dict, selection_sha: str | None, convergence_sha: str | None = None,
) -> dict:
    from baseline_train import select_epoch
    from kernel_test import digest, read_json, source_hashes, verify_file
    from revision_splits import SPLIT_MANIFEST

    state = read_json(directory / "training_complete.json")
    if (
        (state["fold"], state["seed"]) != (fold, seed)
        or state["test_set_accessed"] is not False
        or set(state["methods"]) != {method}
        or state["candidate_id"] != config["candidate_id"]
        or state["selection_sha256"] != selection_sha
        or state.get("convergence_sha256") != convergence_sha
        or state["config"]["learning_rate"] != config["learning_rate"]
        or state["config"]["epochs"] != config["epochs"]
        or state["patience"] != config["patience"]
        or state["source_sha256"] != source_hashes()
        or read_json(directory / SPLIT_MANIFEST) != split
    ):
        raise ValueError(f"Registered training evidence differs in {directory}")
    if convergence_sha is not None and read_json(directory / f"{method}_training_manifest.json")["convergence_sha256"] != convergence_sha:
        raise ValueError(f"300-epoch training manifest does not reference the convergence receipt in {directory}")
    record = state["methods"][method]
    name = "saits_history_state.json" if method == "saits" else f"{method}_history.json"
    history_path = directory / name
    history = read_json(history_path)
    if method == "saits":
        history = history["history"]
    chosen = select_epoch(history)
    if (
        verify_file(record["checkpoint"]).resolve() != (directory / f"{method}_best.pt").resolve()
        or record["history_sha256"] != digest(history_path)
        or not 1 <= len(history) <= config["epochs"]
        or record["trained_epochs"] != len(history)
        or record["selected_epoch"] != chosen["epoch"]
        or record["inner_val_mpjpe"] != chosen["val_mpjpe"]
    ):
        raise ValueError(f"Checkpoint or selected epoch differs in {directory}")
    return record


def ensure_training(args, directory, method, config, fold, seed, split, selection_sha=None, convergence_sha=None):
    from baseline_train import train_registered

    if not directory.exists():
        options = {key: config[key] for key in ("candidate_id", "learning_rate", "epochs", "patience")}
        train_registered(argparse.Namespace(
            method=method, fold=fold, seed=seed, cache=args.cache, ignore_list=args.ignore_list,
            device=args.device, out_dir=directory, selection_sha256=selection_sha,
            convergence_sha256=convergence_sha, **options,
        ))
    elif not (directory / "training_complete.json").is_file():
        raise FileExistsError(f"Partial training requires inspection: {directory}")
    return verified_training(directory, method, config, fold, seed, split, selection_sha, convergence_sha)


def validate_candidate_row(row: dict, method: str, config: dict) -> None:
    if set(row) != set(CSV_FIELDS) or row["method"] != method or row["candidate_id"] != config["candidate_id"]:
        raise ValueError("Unexpected candidate result identity or fields")
    candidate_record(
        {key: str(value) if value is not None else "" for key, value in row.items()},
        config, VALIDATION_SPLIT_SHA256,
    )


def evidence_fields(record: dict | None) -> dict:
    return {
        "checkpoint_sha256": record["checkpoint"]["sha256"] if record else None,
        **{name: record[name] if record else None for name in ("trained_epochs", "selected_epoch", "history_sha256")},
    }


def candidate_path(root: Path, method: str, config: dict) -> Path:
    return root / "candidates" / method / config["candidate_id"]


def grid(args: argparse.Namespace, registration_sha: str) -> None:
    import torch
    from torch.utils.data import DataLoader

    from baseline_train import load_method, split_data
    from kernel_test import read_json, write_json
    from pilot import PilotConfig, seed_everything
    from raw_suite import RawWindowDataset, evaluate_detailed
    from revision_splits import SPLIT_MANIFEST

    device = torch.device(args.device)
    splits, split = split_data(args.cache, FOLD, args.ignore_list)
    require_registered_split(split)
    evaluation_config = PilotConfig(seed=SEED, batch_size=32)
    dataset = RawWindowDataset(
        args.cache, splits["val"], evaluation_config.frames, mode="fixed",
        seed=SEED, max_windows=3,
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    for i, (method, candidate) in enumerate(JOBS):
        # Rotate each 24/100-epoch pair so both cards receive long trials.
        if (i + i // 2) % args.shards != args.shard:
            continue
        directory = candidate_path(args.out_dir, method, candidate)
        path = directory / "candidate_result.json"
        with reserve(directory):
            record = None
            if method in NEURAL_METHODS:
                record = ensure_training(args, directory, method, candidate, FOLD, SEED, split)
            elif not directory.exists():
                directory.mkdir()
                write_json(directory / SPLIT_MANIFEST, split, exclusive=True)
            elif not path.exists():
                raise FileExistsError(f"Partial Hankel candidate requires inspection: {directory}")
            provenance = evidence_fields(record)
            if path.exists():
                completed = read_json(path)
                row = completed["row"]
                validate_candidate_row(row, method, candidate)
                if (
                    completed["registration_sha256"] != registration_sha
                    or read_json(directory / SPLIT_MANIFEST) != split
                    or any(row[name] != value for name, value in provenance.items())
                ):
                    raise ValueError(f"Candidate provenance differs in {directory}")
                print(f"verified existing {method}/{candidate['candidate_id']}", flush=True)
                continue

            config = evaluation_config
            if method == "hankel":
                config = replace(config, hankel_window=candidate["hankel_window"], hankel_rank=candidate["hankel_rank"])
            seed_everything(SEED)
            checkpoint = Path(record["checkpoint"]["path"]) if record else None
            model = load_method(method, config, checkpoint, device)
            metrics, _ = evaluate_detailed(
                model, loader, dataset, CONDITION, MASK_SEED, device, config, extended_metrics=True,
            )
            row = {
                "stage": "inner_validation", "test_set_accessed": False,
                "fold": FOLD, "seed": SEED, "condition": CONDITION, "mask_seed": MASK_SEED, "method": method,
                **candidate, "validation_sequences": int(metrics["test_sequences"]),
                "validation_windows": int(metrics["test_windows"]), "split_sha256": VALIDATION_SPLIT_SHA256,
                **provenance, "mpjpe_window_mean": float(metrics["mpjpe_window_mean"]),
            }
            validate_candidate_row(row, method, candidate)
            write_json(path, {"registration_sha256": registration_sha, "row": row})
            print(f"completed inner validation of {method}/{candidate['candidate_id']}", flush=True)


def collect_grid(args: argparse.Namespace, registration_sha: str) -> None:
    from kernel_test import read_json
    from revision_splits import SPLIT_MANIFEST

    rows = []
    for method, config in JOBS:
        directory = candidate_path(args.out_dir, method, config)
        completed = read_json(directory / "candidate_result.json")
        if completed["registration_sha256"] != registration_sha:
            raise ValueError(f"Registration checksum differs in {directory}")
        row = completed["row"]
        validate_candidate_row(row, method, config)
        split = read_json(directory / SPLIT_MANIFEST)
        require_registered_split(split)
        if method in NEURAL_METHODS:
            record = verified_training(directory, method, config, FOLD, SEED, split, None)
            if any(row[key] != value for key, value in evidence_fields(record).items()):
                raise ValueError(f"Candidate row differs from checkpoint evidence in {directory}")
        rows.append(row)
    output = args.out_dir / "baseline_grid.csv"
    # Refuse to replace a prior collection. The effective order is the registered grid order.
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} candidate rows to {output}", flush=True)


def train_selected(args: argparse.Namespace, registration_sha: str) -> None:
    from baseline_train import split_data
    from bridge_ablation import TRAINING_SEEDS
    from kernel_test import digest, read_json

    selection_sha = digest(args.selection)
    declared = read_json(args.selection)
    expected = select(args.candidates, args.split_manifest)
    if selection_sha != args.selection_sha256.lower() or declared != expected:
        raise ValueError("Selected configuration differs from the verified inner-validation grid")
    if args.out_dir.resolve() == args.candidates.parent.resolve():
        raise ValueError("Selected training needs an output directory separate from grid trials")
    configs = declared["winners"]
    convergence_sha = None
    if getattr(args, "command", None) == "retrain-cap300":
        receipt = verify_convergence(args.convergence_dir, args.review_dir, selection_sha, declared["candidates_sha256"])
        if receipt["decision"] != RETRAIN:
            raise ValueError("The registered convergence decision retains the 100-epoch checkpoints")
        output, previous = args.out_dir.resolve(), args.previous_runs.resolve(strict=True)
        if output.is_relative_to(previous) or previous.is_relative_to(output):
            raise ValueError("300-epoch retraining requires a fresh tree separate from the 100-epoch runs")
        configs = effective_configs(configs, cap=CAP300)
        convergence_sha = receipt["artifacts"]["receipt"]["sha256"]
    _, registered_split = split_data(args.cache, FOLD, args.ignore_list)
    require_registered_split(registered_split)
    print(json.dumps({"registration_sha256": registration_sha, "selection_sha256": selection_sha,
                      "convergence_sha256": convergence_sha}), flush=True)
    splits = {0: registered_split, **{fold: split_data(args.cache, fold, args.ignore_list)[1] for fold in range(1, 5)}}
    for index, (fold, seed, method) in enumerate(product(range(5), TRAINING_SEEDS, NEURAL_METHODS)):
        # Alternate method assignments across fold/seed pairs.
        if (index + index // len(NEURAL_METHODS)) % args.shards != args.shard:
            continue
        candidate = configs[method]
        directory = args.out_dir / f"fold{fold}" / f"seed{seed}" / method
        with reserve(directory):
            ensure_training(args, directory, method, candidate, fold, seed, splits[fold], selection_sha, convergence_sha)
            print(f"verified selected {method} fold={fold} seed={seed}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    commands = {
        "grid": subcommands.add_parser("grid"),
        "collect-grid": subcommands.add_parser("collect-grid"),
        "train-selected": subcommands.add_parser("train-selected"),
        "retrain-cap300": subcommands.add_parser("retrain-cap300"),
    }
    for name, command in commands.items():
        command.add_argument("--out-dir", type=Path, required=True)
        command.add_argument("--decisions", type=Path, required=True)
        if name != "collect-grid":
            command.add_argument("--cache", type=Path, required=True)
            command.add_argument("--ignore-list", type=Path, required=True)
            command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
            command.add_argument("--shard", type=int, default=0)
            command.add_argument("--shards", type=int, default=1)
    for name in ("train-selected", "retrain-cap300"):
        for path in ("selection", "candidates", "split-manifest"):
            commands[name].add_argument(f"--{path}", type=Path, required=True)
        commands[name].add_argument("--selection-sha256", required=True)
    for path in ("convergence-dir", "review-dir", "previous-runs"):
        commands["retrain-cap300"].add_argument(f"--{path}", type=Path, required=True)
    args = parser.parse_args()
    if args.command != "collect-grid" and not 0 <= args.shard < args.shards:
        parser.error("shard must be between zero and shards minus one")
    marker = CONVERGENCE_REGISTRATION if args.command == "retrain-cap300" else REGISTRATION
    sha = registration(args.decisions, marker)
    {"grid": grid, "collect-grid": collect_grid, "train-selected": train_selected,
     "retrain-cap300": train_selected}[args.command](args, sha)


if __name__ == "__main__":
    main()
