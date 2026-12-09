"""Freeze and run the seven new T3.3 baselines on the original T3.2 test cells."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from baseline_approval import require_main_approval, verify_frozen_approval
from baseline_convergence_gate import CAP100, CAP300, RETRAIN, effective_configs, verify_convergence
from baseline_train import METHODS, TRAINED, load_method, select_epoch, split_data
from bridge_ablation import CONDITIONS, MASK_SEEDS, TRAINING_SEEDS, save_results
from external_baselines import SAITS_CONFIG
from kernel_test import PAIRS, digest, evaluation_runtime, file_record, now, read_json, source_hashes, verify_cell, verify_file, write_json
from pilot import PilotConfig, seed_everything
from raw_suite import RawWindowDataset, evaluate_detailed
from revision_metrics import load_aist_smpl_scales
from revision_splits import SPLIT_MANIFEST
from select_baseline_grid import CANDIDATE_FIELDS, select

STAGE = "revision_frozen_baseline_test"
REFERENCE_STAGE = "revision_frozen_kernel_test"
REPOSITORY = Path(__file__).resolve().parents[2]


def environment() -> dict:
    return {name: importlib.metadata.version(name) for name in ("numpy", "torch", "scipy", "pypots")}


def output_pair(root: Path, fold: int, seed: int) -> Path:
    return root / f"fold{fold}" / f"seed{seed}"


def selected_configs(evidence: dict) -> dict:
    selection_path = verify_file(evidence["selection"])
    winners = select(verify_file(evidence["candidates"]), verify_file(evidence["split_manifest"]))
    if read_json(selection_path) != winners:
        raise ValueError("Baseline selection differs from the registered inner-validation grid")
    return {method: {key: row[key] for key in CANDIDATE_FIELDS} for method, row in winners["winners"].items()}


def convergence_config(evidence: dict, review_dir: Path, initial_dir: Path, retrain_dir: Path | None):
    configs = selected_configs(evidence)
    digests = (evidence["selection"]["sha256"], evidence["candidates"]["sha256"])
    initial = verify_convergence(initial_dir, review_dir, *digests)
    retrain = initial["decision"] == RETRAIN
    if retrain != (retrain_dir is not None):
        raise ValueError("Final convergence evidence must follow the registered 100-epoch decision")
    cap = CAP300 if retrain else CAP100
    audits = {"cap100": initial["artifacts"]}
    source = initial
    prior_sha = None
    if retrain:
        prior_sha = initial["artifacts"]["receipt"]["sha256"]
        source = verify_convergence(retrain_dir, review_dir, *digests, cap=cap, prior_sha256=prior_sha)
        audits["cap300"] = source["artifacts"]
    return effective_configs(configs, cap=cap), audits, source["runs"], prior_sha


def match_audited_checkpoint(record: dict, audit: dict) -> None:
    if (
        record["checkpoint"]["sha256"] != audit["checkpoint_sha256"]
        or record["history_sha256"] != audit["history_sha256"]
        or record["trained_epochs"] != int(audit["T"])
        or record["evidence"][0]["sha256"] != audit["split_sha256"]
    ):
        raise ValueError("The proposed checkpoint was not in the final convergence evidence")


def training_sources(directory: Path) -> dict:
    directory = directory.resolve(strict=True)
    sources = {path.name: digest(path) for path in sorted(directory.glob("*.py"))}
    required = {"baseline_train.py", "baseline_tuning.py", "select_baseline_grid.py", "kernel_test.py"}
    if not required.issubset(sources):
        raise ValueError("Expected an archived registered-training source directory")
    return {"directory": str(directory), "sha256": sources}


def method_config(config: PilotConfig, method: str, configs: dict) -> PilotConfig:
    if method == "hankel":
        chosen = configs[method]
        return replace(config, hankel_window=chosen["hankel_window"], hankel_rank=chosen["hankel_rank"])
    if method in TRAINED:
        chosen = configs[method]
        return replace(config, epochs=chosen["epochs"], learning_rate=chosen["learning_rate"])
    return config


def completed_training(root: Path, run: dict, sources: dict, configs: dict, selection_sha: str,
                       convergence_sha: str | None) -> dict:
    fold, seed = run["fold"], run["seed"]
    pair = output_pair(root, fold, seed)
    methods = {name: {"checkpoint": {"sha256": None}, "selected_epoch": None} for name in METHODS}
    dependencies = environment()
    for method in TRAINED:
        directory = pair / method
        split_path = directory / SPLIT_MANIFEST
        finished = directory / "training_complete.json"
        manifest_path = directory / f"{method}_training_manifest.json"
        state, manifest = read_json(finished), read_json(manifest_path)
        chosen = configs[method]
        config = method_config(PilotConfig(seed=seed, batch_size=16), method, configs)
        expected = {
            "fold": fold, "seed": seed, "test_set_accessed": False,
            "candidate_id": chosen["candidate_id"], "selection_sha256": selection_sha,
            "config": asdict(config), "patience": chosen["patience"], "amp": True,
            "source_sha256": sources,
        }
        if (
            read_json(split_path) != run["split"]
            or any(state[key] != value or manifest[key] != value for key, value in expected.items())
            or state.get("convergence_sha256") != convergence_sha or manifest.get("convergence_sha256") != convergence_sha
            or state["test_set_accessed"] is not False or manifest["test_set_accessed"] is not False
            or state["amp"] is not True or manifest["amp"] is not True
            or set(state["methods"]) != {method}
            or manifest["stage"] != "revision_baseline_inner_validation"
            or (manifest["validation_condition"], manifest["validation_mask_seed"]) != ("mixed", seed + 1000)
            or state["training_runtime"] != manifest["training_runtime"]
            or state["training_runtime"]["device_type"] != "cuda"
            or state["training_runtime"]["device_name"] != "NVIDIA RTX A6000"
            or manifest["dependencies"] != dependencies
            or (method == "saits" and manifest["saits"] != SAITS_CONFIG)
        ):
            raise ValueError(f"Training provenance differs in {directory}")
        record = state["methods"][method]
        history = directory / ("saits_history_state.json" if method == "saits" else f"{method}_history.json")
        records = read_json(history)
        if method == "saits":
            records = records["history"]
        best = select_epoch(records)
        if (
            not 1 <= len(records) <= config.epochs or len(records) != record["trained_epochs"]
            or [row["epoch"] for row in records] != list(range(1, len(records) + 1))
            or digest(history) != record["history_sha256"] or best["epoch"] != record["selected_epoch"]
            or best["val_mpjpe"] != record["inner_val_mpjpe"]
        ):
            raise ValueError(f"Selected training history differs for {method} at {pair}")
        checkpoint = verify_file(record["checkpoint"])
        if checkpoint.resolve() != (directory / f"{method}_best.pt").resolve(strict=True):
            raise ValueError(f"Checkpoint path differs for {method}")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["config"] != expected["config"] or (method == "saits" and saved["saits"] != SAITS_CONFIG):
            raise ValueError(f"Checkpoint configuration differs for {method} at {pair}")
        if any(not bool(torch.isfinite(value).all()) for value in saved["model"].values()):
            raise FloatingPointError(f"Nonfinite selected {method} checkpoint")
        load_method(method, config, checkpoint, torch.device("cpu"))
        methods[method] = {**record, "evidence": [file_record(path) for path in (
            split_path, finished, manifest_path, history,
        )]}
    return methods


def freeze(args: argparse.Namespace) -> None:
    approval = require_main_approval(REPOSITORY)
    root = args.out_dir.resolve()
    destination = root / "test_freeze.json"
    if destination.exists():
        raise FileExistsError("Baseline test freeze already exists")
    selection_evidence = {name: file_record(getattr(args, name)) for name in ("selection", "candidates", "split_manifest")}
    configs, audits, audited_runs, convergence_sha = convergence_config(
        selection_evidence, args.review_dir, args.convergence_dir, args.cap300_convergence_dir,
    )
    selection_sha = selection_evidence["selection"]["sha256"]
    archived_sources = training_sources(args.training_source)
    reference_record = file_record(args.kernel_freeze)
    manifest = read_json(args.kernel_summary / "kernel_test_manifest.json")
    reference_outputs = {
        "result_sha256": file_record(args.kernel_summary / "kernel_ablation.csv"),
        "sequence_result_sha256": file_record(args.kernel_summary / "kernel_sequence_results.csv"),
    }
    reference = read_json(args.kernel_freeze)
    if (
        manifest["stage"] != REFERENCE_STAGE or manifest["test_set_accessed"] is not True
        or manifest["freeze_sha256"] != reference_record["sha256"]
        or any(record["sha256"] != manifest[key] for key, record in reference_outputs.items())
        or reference["stage"] != REFERENCE_STAGE or reference["models_frozen"] is not True
        or reference["test_set_accessed"] is not False or reference["proposed_method"] != "B3_K5"
        or reference["mask_seeds"] != MASK_SEEDS or reference["training_seeds"] != list(TRAINING_SEEDS)
        or (reference["frames"], reference["stride"], reference["batch_size"], reference["num_workers"]) != (128, 128, 32, 0)
        or len(reference["runs"]) != len(PAIRS)
        or {(run["fold"], run["seed"]) for run in reference["runs"]} != set(PAIRS)
    ):
        raise ValueError("C results and original freeze must agree")
    decisions = args.decisions.read_text(encoding="utf-8")
    if "**G1：走 S1 线（作者同意）。**" not in decisions:
        raise ValueError("Author's S1 decision is missing")
    for key in ("metadata", "ignore_list", "protocol"):
        verify_file(reference[key])
    cache = Path(reference["raw_cache_dir"])
    verify_motions(reference)
    sources = source_hashes()
    runs = []
    with np.load(verify_file(reference["metadata"]), allow_pickle=False) as metadata:
        names, lengths = metadata["names"].astype(str), metadata["lengths"]
    for run in reference["runs"]:
        splits, split = split_data(cache, run["fold"], Path(reference["ignore_list"]["path"]))
        indices = [int(index) for index in splits["test"] if lengths[index] >= 128]
        if run["split"] != split or run["eligible_test_indices"] != indices or run["eligible_test_sequences"] != names[indices].tolist():
            raise ValueError("T3.3 test fold differs from T3.2")
        fields = {name: run[name] for name in ("fold", "seed", "eligible_test_indices", "eligible_test_sequences",
                                                "excluded_short_test_sequences", "split")}
        if run["fold"] == 0 and split != read_json(verify_file(selection_evidence["split_manifest"])):
            raise ValueError("Selected tuning and reference test use different fold-0 splits")
        methods = completed_training(args.runs, run, archived_sources["sha256"], configs, selection_sha, convergence_sha)
        for method in TRAINED:
            match_audited_checkpoint(methods[method], audited_runs[method, run["fold"], run["seed"]])
        runs.append({**fields, "methods": methods})
        print(f"freeze checked fold={run['fold']} seed={run['seed']}; test motion data unopened", flush=True)
    value = {
        **{name: reference[name] for name in ("metadata", "ignore_list", "protocol", "raw_cache_dir", "motion_file_stat",
                                              "aist_motion_zip", "frames", "stride", "batch_size", "num_workers",
                                              "mask_seeds", "training_seeds")},
        "stage": STAGE, "created_at_utc": now(), "models_frozen": True, "proposed_method": "B3_K5",
        "test_set_accessed": False, "test_output_dir": str(root),
        "approval": approval,
        "decisions": file_record(args.decisions), "reference_kernel_freeze": reference_record,
        "reference_kernel_manifest": file_record(args.kernel_summary / "kernel_test_manifest.json"),
        "reference_kernel_results": reference_outputs,
        "selection_evidence": selection_evidence, "selected_configs": configs, "training_source": archived_sources,
        "convergence_evidence": audits,
        "source_sha256": sources, "dependencies": environment(), "runs": runs,
    }
    root.mkdir(parents=True, exist_ok=True)
    write_json(destination, value, exclusive=True)
    print(json.dumps({"freeze_sha256": digest(destination), "selection_sha256": selection_sha,
                      "trained_checkpoints": len(runs) * len(TRAINED)}), flush=True)


def verify_motions(frozen: dict) -> None:
    motion = (Path(frozen["raw_cache_dir"]) / "motions_f32.npy").stat()
    if frozen["motion_file_stat"] != {"bytes": motion.st_size, "mtime_ns": motion.st_mtime_ns}:
        raise ValueError("Motion cache metadata differs from the original freeze")
    archive = frozen["aist_motion_zip"]
    if archive and Path(archive["path"]).stat().st_size != archive["bytes"]:
        raise ValueError("AIST++ archive size changed")


def verified_freeze(path: Path) -> dict:
    approval = require_main_approval(REPOSITORY)
    frozen = read_json(path)
    verify_frozen_approval(frozen, approval)
    if (
        frozen["stage"] != STAGE or frozen["models_frozen"] is not True or frozen["test_set_accessed"] is not False
        or not {"selection_evidence", "selected_configs", "training_source", "convergence_evidence"}.issubset(frozen)
        or frozen["source_sha256"] != source_hashes() or frozen["dependencies"] != environment()
        or path.resolve() != Path(frozen["test_output_dir"]) / "test_freeze.json"
        or frozen["mask_seeds"] != MASK_SEEDS or frozen["training_seeds"] != list(TRAINING_SEEDS)
        or (frozen["frames"], frozen["stride"], frozen["batch_size"], frozen["num_workers"]) != (128, 128, 32, 0)
        or len(frozen["runs"]) != len(PAIRS)
        or {(run["fold"], run["seed"]) for run in frozen["runs"]} != set(PAIRS)
    ):
        raise ValueError("Test freeze does not match this evaluator")
    for field in ("metadata", "ignore_list", "protocol", "decisions", "reference_kernel_freeze", "reference_kernel_manifest"):
        verify_file(frozen[field])
    for record in frozen["reference_kernel_results"].values():
        verify_file(record)
    audits = frozen["convergence_evidence"]
    for stage in audits.values():
        for record in stage.values():
            verify_file(record)
    configs, verified_audits, audited_runs, _ = convergence_config(
        frozen["selection_evidence"], Path(audits["cap100"]["review_manifest"]["path"]).parent,
        Path(audits["cap100"]["receipt"]["path"]).parent,
        Path(audits["cap300"]["receipt"]["path"]).parent if "cap300" in audits else None,
    )
    if (
        audits != verified_audits or frozen["selected_configs"] != configs
        or frozen["training_source"] != training_sources(Path(frozen["training_source"]["directory"]))
    ):
        raise ValueError("Selected baseline configuration or archived training source changed")
    verify_motions(frozen)
    for run in frozen["runs"]:
        if set(run["methods"]) != set(METHODS):
            raise ValueError("Incomplete baseline method grid")
        for name in METHODS:
            record = run["methods"][name]
            if name in TRAINED:
                verify_file(record["checkpoint"])
                for artifact in record["evidence"]:
                    verify_file(artifact)
                match_audited_checkpoint(record, audited_runs[name, run["fold"], run["seed"]])
            elif record != {"checkpoint": {"sha256": None}, "selected_epoch": None}:
                raise ValueError("An analytic baseline has unexpected checkpoint metadata")
    return frozen


def cell_paths(directory: Path):
    return {(method, condition): directory / "cells" / f"{method}-{condition}.json"
            for method, condition in product(METHODS, CONDITIONS)}


def evaluate(args: argparse.Namespace) -> None:
    frozen = verified_freeze(args.freeze)
    freeze_hash = digest(args.freeze)
    run = next(run for run in frozen["runs"] if (run["fold"], run["seed"]) == (args.fold, args.seed))
    directory = output_pair(Path(frozen["test_output_dir"]), args.fold, args.seed)
    manifest_path = directory / "test_manifest.json"
    paths = cell_paths(directory)
    if manifest_path.exists():
        read_pair(directory, run, freeze_hash)
        print("Baseline evaluation already complete", flush=True)
        return
    (directory / "cells").mkdir(parents=True, exist_ok=True)
    lock = directory / "evaluation.lock.json"
    write_json(lock, {"started_at_utc": now(), "freeze_sha256": freeze_hash}, exclusive=True)
    try:
        if any(path.with_suffix(".intent.json").exists() and not path.exists() for path in paths.values()):
            raise RuntimeError("An unfinished held-out test cell requires review")
        config = PilotConfig(seed=args.seed, batch_size=32)
        seed_everything(args.seed)
        device = torch.device(args.device)
        runtime = evaluation_runtime(device)
        reference_manifest = read_json(verify_file(frozen["reference_kernel_manifest"]))
        original = next(record for record in reference_manifest["runtime_by_run"]
                        if (record["fold"], record["seed"]) == (args.fold, args.seed))
        if runtime != {key: value for key, value in original.items() if key not in {"fold", "seed"}}:
            raise ValueError("Baseline evaluation runtime differs from the reference kernel evaluation")
        dataset = RawWindowDataset(Path(frozen["raw_cache_dir"]), np.asarray(run["eligible_test_indices"]),
                                   config.frames, mode="fixed", seed=args.seed, stride=128)
        if dataset.names[run["eligible_test_indices"]].tolist() != run["eligible_test_sequences"]:
            raise ValueError("Frozen test sequence order differs")
        loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
        archive = frozen["aist_motion_zip"]
        scales = load_aist_smpl_scales(Path(archive["path"]), run["eligible_test_sequences"]) if archive else {}
        for method in METHODS:
            record = run["methods"][method]
            selected = method_config(config, method, frozen["selected_configs"])
            model = load_method(method, selected, Path(record["checkpoint"]["path"]) if method in TRAINED else None, device)
            parameters = sum(parameter.numel() for parameter in model.parameters()) if isinstance(model, nn.Module) else 0
            for condition, mask_seed in MASK_SEEDS.items():
                path = paths[method, condition]
                if path.exists():
                    verify_cell(read_json(path), run, method, condition, freeze_hash, expected_runtime=runtime)
                    continue
                write_json(path.with_suffix(".intent.json"), {"started_at_utc": now(), "freeze_sha256": freeze_hash}, exclusive=True)
                metrics, details = evaluate_detailed(model, loader, dataset, condition, mask_seed, device, selected,
                                                       extended_metrics=True, smpl_scales=scales)
                del metrics["milliseconds_per_window"]
                cell = {
                    "freeze_sha256": freeze_hash, "fold": args.fold, "seed": args.seed,
                    "method": method, "condition": condition, "mask_seed": mask_seed, "parameters": parameters,
                    "checkpoint_sha256": record["checkpoint"]["sha256"], "selected_epoch": record["selected_epoch"],
                    "runtime": runtime, "metrics": metrics, "sequences": details,
                }
                verify_cell(cell, run, method, condition, freeze_hash, expected_runtime=runtime)
                write_json(path, cell)
                print(f"test fold={args.fold} seed={args.seed} {method}/{condition} completed", flush=True)
            del model
        write_json(manifest_path, {
            "stage": STAGE, "freeze_sha256": freeze_hash, "test_set_accessed": True,
            "fold": args.fold, "seed": args.seed, "completed_at_utc": now(), "runtime": runtime,
            "cells": {path.name: digest(path) for path in paths.values()},
        }, exclusive=True)
    except BaseException as error:
        write_json(lock, {"failed_at_utc": now(), "freeze_sha256": freeze_hash, "error": str(error), "requires_review": True})
        raise
    lock.unlink()


def read_pair(directory: Path, run: dict, freeze_hash: str) -> tuple[list[dict], list[dict], dict]:
    manifest = read_json(directory / "test_manifest.json")
    paths = cell_paths(directory)
    if (
        manifest["stage"] != STAGE or manifest["freeze_sha256"] != freeze_hash or manifest["test_set_accessed"] is not True
        or (manifest["fold"], manifest["seed"]) != (run["fold"], run["seed"])
        or manifest["cells"] != {path.name: digest(path) for path in paths.values()}
    ):
        raise ValueError(f"Completed baseline evidence changed in {directory}")
    scores, sequences = [], []
    for (method, condition), path in paths.items():
        cell = read_json(path)
        verify_cell(cell, run, method, condition, freeze_hash, expected_runtime=manifest["runtime"])
        keys = {key: cell[key] for key in ("fold", "seed", "method", "condition", "mask_seed")}
        scores.append({**keys, **{key: cell[key] for key in ("parameters", "checkpoint_sha256", "selected_epoch")}, **cell["metrics"]})
        sequences.extend({**keys, **record} for record in cell["sequences"])
    return scores, sequences, manifest["runtime"]


def summarize(args: argparse.Namespace) -> None:
    frozen = verified_freeze(args.freeze)
    freeze_hash = digest(args.freeze)
    root = Path(frozen["test_output_dir"])
    rows, sequences, runtimes = [], [], []
    for run in frozen["runs"]:
        fold, seed = run["fold"], run["seed"]
        pair_rows, pair_sequences, runtime = read_pair(output_pair(root, fold, seed), run, freeze_hash)
        rows.extend(pair_rows)
        sequences.extend(pair_sequences)
        runtimes.append({"fold": fold, "seed": seed, **runtime})
    if any({k: v for k, v in runtime.items() if k not in {"fold", "seed"}} !=
           {k: v for k, v in runtimes[0].items() if k not in {"fold", "seed"}} for runtime in runtimes[1:]):
        raise ValueError("Baseline evaluation runtime differs across fold-seed pairs")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = args.out_dir / "baseline_test.csv"
    details = args.out_dir / "baseline_sequence_results.csv"
    save_results(result, rows)
    save_results(details, sequences)
    write_json(args.out_dir / "baseline_test_manifest.json", {
        "stage": STAGE, "freeze_sha256": freeze_hash, "test_set_accessed": True,
        "reference_kernel_freeze_sha256": frozen["reference_kernel_freeze"]["sha256"],
        "selection_sha256": frozen["selection_evidence"]["selection"]["sha256"],
        "convergence_receipt_sha256": {cap: files["receipt"]["sha256"]
                                       for cap, files in frozen["convergence_evidence"].items()},
        "rows": len(rows), "sequence_rows": len(sequences), "runtime_by_run": runtimes,
        "result_sha256": digest(result), "sequence_result_sha256": digest(details),
        "dependencies": frozen["dependencies"], "created_at_utc": now(),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freezing = commands.add_parser("freeze")
    for flag in ("runs", "kernel-freeze", "kernel-summary", "decisions", "out-dir", "selection", "candidates",
                 "split-manifest", "training-source", "review-dir", "convergence-dir"):
        freezing.add_argument(f"--{flag}", required=True, type=Path)
    freezing.add_argument("--cap300-convergence-dir", type=Path)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--freeze", required=True, type=Path)
    evaluation.add_argument("--fold", required=True, type=int, choices=range(5))
    evaluation.add_argument("--seed", required=True, type=int, choices=TRAINING_SEEDS)
    evaluation.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    summary = commands.add_parser("summarize")
    summary.add_argument("--freeze", required=True, type=Path)
    summary.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    {"freeze": freeze, "evaluate": evaluate, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
