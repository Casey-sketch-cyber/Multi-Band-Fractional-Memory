"""Train and evaluate the approved G3 matched-lag controls on the milestone C pipeline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from bridge_ablation import check_training_run, save_results
from bridge_stability import nonfinite_fields, selected_epoch
from fractional_models import tempered_gl_coefficients
from fractional_screen import (
    PRIMARY_CONDITIONS, SCREEN_CONDITIONS, build_long_expert, build_short_expert,
    evaluate_router, load_checkpoint, train_extension,
)
from kernel_diagnostics import kernel_statistics
from kernel_test import (
    MASK_SEEDS, PAIRS, digest, evaluation_runtime, file_record, now, read_json,
    verify_cell, verify_file, write_json,
)
from pilot import DurationAwareExpertRouter, PilotConfig, choreography_group, seed_everything
from raw_suite import RawWindowDataset, evaluate_detailed, make_train_val_loaders
from revision_splits import revision_split


METHODS = ("B3_K4L", "B3_K4Lw")
APPROVAL = "c32e9746159cebe965911ddfe347d99efb9138fe"
PLAN_SHA = "1d6f898d8a5b5899ae9e2304c2e815db7403ca4798494269f3f5f2b7ce08b16c"
C_FREEZE_SHA = "bfae4b572501c6fd588993c6069ffa292db03bd40c51138afe6a06057972a010"
C_MANIFEST_SHA = "cedae980978f25c355a35cfd9f5673fea177bfd424f3024d8c5f3c0f2a6f00c7"
C_SEQUENCES_SHA = "453042029aabf743e38e43ac168b4a778ec1cfa63612e967541a6431a0ac20ea"
ROLE = "post_hoc"


def require(check: bool, message: str) -> None:
    if not check:
        raise ValueError(message)


def pinned(path: Path, expected: str) -> Path:
    require(digest(path) == expected, f"Approved input hash mismatch: {path}")
    return path


def check_source_hashes(expected: dict[str, str], *, skip: tuple[str, ...] = ()) -> None:
    for name, checksum in expected.items():
        if name not in skip:
            pinned(Path(__file__).parent / name, checksum)


def source_records() -> dict[str, str]:
    return {source.name: digest(source) for source in sorted(Path(__file__).parent.glob("*.py"))}


def base_inputs(run: dict, cache: Path, ignore_list: Path, names: np.ndarray) -> dict:
    fold, seed = run["fold"], run["seed"]
    reference = run["methods"]["B3_K5"]
    k5 = verify_file(reference["checkpoint"])
    files = {Path(item["path"]).name: verify_file(item) for item in reference["evidence"]}
    environment = read_json(files["training_environment.json"])
    timing = read_json(files["training_timing.json"])
    require(environment["source_sha256"] == timing["source_sha256"]
            == reference["training_source_sha256"], "K5 training provenance changed")
    check_source_hashes(environment["source_sha256"], skip=("bridge_stability.py", "smoke_fractional.py"))
    splits, split = revision_split(names, fold, ignore_list)
    require(split == run["split"], f"C split mismatch, fold {fold}")
    short = verify_file(run["short_checkpoint"])
    base = short.parent
    check_training_run(base, "raw_suite_manifest.json", split, fold, seed)
    screen = check_training_run(k5.parent, "screen_manifest.json", split, fold, seed)
    gap = base / "gap_router_best.pt"
    recorded = environment["base_checkpoint_sha256"]
    require(Path(screen["initialization"]).resolve() == gap
            and recorded["matched_tcn"] == run["short_checkpoint"]["sha256"],
            "K5 base initialization differs")
    pinned(gap, recorded["gap_router"])
    config = PilotConfig(seed=seed, epochs=8, batch_size=16, learning_rate=1e-4)
    require(screen["config"] == asdict(config) and screen["memory_lr_multiplier"] == 10
            and list(PRIMARY_CONDITIONS) == screen["primary_conditions"]
            and list(SCREEN_CONDITIONS) == screen["screen_conditions"]
            and list(SCREEN_CONDITIONS) == screen["training_mask_curriculum"]
            and "B3_K5" in screen["variants"],
            f"K5 training settings differ for fold={fold} seed={seed}")
    return {
        "cache": cache, "splits": splits, "config": config, "short": short, "gap": gap,
        "base_hashes": recorded, "k5": k5, "k5_selected_epoch": reference["selected_epoch"],
        "k5_sha256": reference["checkpoint"]["sha256"], "environment": environment,
    }


def matched_decay(target: float, size: int) -> float:
    lags = np.arange(size, dtype=np.float64)

    def mean(decay: float) -> float:
        weights = np.exp(-decay * lags)
        return float(weights @ lags / weights.sum())

    lo, hi = 0.0, 100.0
    require(mean(hi) <= target <= mean(lo), f"Unmatchable {size}-tap mean lag: {target}")
    for _ in range(80):
        center = (lo + hi) / 2
        if mean(center) > target:
            lo = center
        else:
            hi = center
    decay = (lo + hi) / 2
    require(abs(mean(decay) - target) <= 1e-10, f"Double-precision lag mismatch: {target}")
    return decay


@torch.no_grad()
def initialize_control(expert: torch.nn.Module, reference_bands: list[dict]) -> dict:
    memory = expert.backbone.memory
    targets = [band["mean_lag_frames"] for band in reference_bands]
    require(len(targets) == 3 and memory.kernel_size == 97, "Expected three 97-tap bands")
    decays = [matched_decay(target, memory.kernel_size) for target in targets]
    memory.raw_beta.zero_().requires_grad_(False)
    memory.raw_decay.copy_(memory.raw_decay.new_tensor(decays).sqrt())
    bands = kernel_statistics(expert)
    require(memory.raw_decay.requires_grad and all(
        band["beta"] == 1.0 and abs(band["mean_lag_frames"] - target) <= 1e-5
        for band, target in zip(bands, targets)
    ), "FP32 initialization differs from approved matched lags")
    return {"target_mean_lag_frames": targets, "solved_decay": decays, "bands": bands}


def epoch_bands(record: dict, device: torch.device) -> list[dict]:
    decay = torch.tensor(record["tempering_decays"], dtype=torch.float32, device=device)
    require(decay.shape == (3,) and torch.isfinite(decay).all().item()
            and record["fractional_orders"] == [1.0] * 3, "Invalid K4L epoch parameters")
    weights = tempered_gl_coefficients(torch.ones_like(decay), decay, 97).T.cpu().double()
    weights = weights / weights.sum(dim=1, keepdim=True)
    return [
        {
            "band": band + 1, "beta": 1.0, "lambda": value,
            "mean_lag_frames": float(weights[band] @ torch.arange(97, dtype=torch.float64)),
            "zero_lag_mass": float(weights[band, 0]),
        }
        for band, value in enumerate(record["tempering_decays"])
    ]


def load_approved(args: argparse.Namespace) -> tuple[dict, dict, Path, Path, np.ndarray]:
    pinned(args.plan, PLAN_SHA)
    c = read_json(pinned(args.c_freeze, C_FREEZE_SHA))
    manifest = read_json(pinned(args.c_manifest, C_MANIFEST_SHA))
    require(manifest["freeze_sha256"] == C_FREEZE_SHA
            and manifest["sequence_result_sha256"] == C_SEQUENCES_SHA
            and manifest["test_set_accessed"] is True and c["models_frozen"] is True
            and [(run["fold"], run["seed"]) for run in c["runs"]] == list(PAIRS)
            and c["mask_seeds"] == MASK_SEEDS
            and (c["frames"], c["stride"], c["batch_size"], c["num_workers"]) == (128, 128, 32, 0),
            "Milestone C provenance is inconsistent")
    cache = Path(c["raw_cache_dir"])
    stat = (cache / "motions_f32.npy").stat()
    require(c["motion_file_stat"] == {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns},
            "Frozen motion cache file changed")
    with np.load(verify_file(c["metadata"])) as metadata:
        names = metadata["names"].astype(str)
    return c, manifest, cache, verify_file(c["ignore_list"]), names


def approved_runtime(manifest: dict, fold: int, seed: int) -> torch.device:
    seed_everything(seed)
    device = torch.device("cuda")
    expected = next(row for row in manifest["runtime_by_run"]
                    if (row["fold"], row["seed"]) == (fold, seed))
    runtime = evaluation_runtime(device)
    require(runtime == {key: value for key, value in expected.items() if key not in {"fold", "seed"}},
            f"Runtime differs from frozen C: {runtime}")
    return device


def pair_dir(output: Path, fold: int, seed: int) -> Path:
    return output / f"fold{fold}" / f"seed{seed}"


def train(args: argparse.Namespace) -> None:
    c, manifest, cache, ignore_list, names = load_approved(args)
    # The supervisor audits the full grid before starting any fit.
    fold, seed = args.fold, args.seed
    run = next(row for row in c["runs"] if (row["fold"], row["seed"]) == (fold, seed))
    item = base_inputs(run, cache, ignore_list, names)
    device = approved_runtime(manifest, fold, seed)
    environment = item["environment"]
    require(environment["amp"] is True and environment["amp_dtype"] == str(torch.get_autocast_dtype("cuda"))
            and environment["num_workers"] == 0, "Original K5 AMP or loader settings differ")
    directory = pair_dir(args.output, fold, seed)
    directory.mkdir(parents=True, exist_ok=False)
    sources = source_records()
    status = directory / "training_status.json"
    write_json(status, {"status": "training", "started_at_utc": now(), "sources": sources}, exclusive=True)
    try:
        config = item["config"]
        short = build_short_expert(item["short"], device)
        original, _ = build_long_expert("continued")
        load_checkpoint(original, item["gap"])
        original.to(device).eval()

        def loaders():
            return make_train_val_loaders(cache, item["splits"], config, 2, 3, False, num_workers=0)

        _, val = loaders()
        metrics, _ = evaluate_router(DurationAwareExpertRouter(short, original), val, config)
        baseline = {condition: metrics[condition]["mpjpe"] for condition in SCREEN_CONDITIONS}
        k5, _ = build_long_expert("B3_K5")
        initial = kernel_statistics(k5)
        require(not load_checkpoint(k5, item["k5"])["missing"], "Incomplete frozen K5 checkpoint")
        selected = kernel_statistics(k5)
        controls = {}
        for method, bands in zip(METHODS, (initial, selected)):
            seed_everything(seed)
            train_loader, val_loader = loaders()
            expert, weight = build_long_expert("B3_K5")
            require(weight == 0.0, "Expected position/velocity/bone loss only")
            load_checkpoint(expert, item["gap"])
            expert.to(device)
            initialization = initialize_control(expert, bands)
            write_json(directory / f"{method}_initialization.json", {
                **initialization, "reference": "K5_initial" if method == METHODS[0] else "K5_selected",
                "uses_trained_k5_information": method == METHODS[1],
                "reference_k5_sha256": item["k5_sha256"], "reference_k5_selected_epoch": item["k5_selected_epoch"],
            }, exclusive=True)
            print(f"training fold={fold} seed={seed} {method}", flush=True)
            expert, history = train_extension(
                method, expert, short, train_loader, val_loader, config, device, directory,
                baseline, weight, 10.0,
            )
            stable = read_json(directory / f"{method}_stability.json")
            chosen = selected_epoch(history)["epoch"]
            require(1 <= len(history) <= 8 and not any(nonfinite_fields(row) for row in history)
                    and stable["status"] == "completed" and stable["first_nonfinite"] is None
                    and stable["best_epoch"] == chosen and stable["finite_optimizer_steps"] > 0,
                    f"Incomplete or nonfinite {method} training")
            trajectory = [{"epoch": 0, "bands": initialization["bands"]}]
            trajectory.extend({"epoch": row["epoch"], "bands": epoch_bands(row, device)} for row in history)
            selected_bands = kernel_statistics(expert)
            require(all(row["beta"] == 1.0 for row in selected_bands), "Frozen beta changed")
            controls[method] = {
                "variant": method, "checkpoint": file_record(directory / f"{method}_best.pt"),
                "initialization": file_record(directory / f"{method}_initialization.json"),
                "history": file_record(directory / f"{method}_history.json"),
                "stability": file_record(directory / f"{method}_stability.json"),
                "epochs": len(history), "selected_epoch": chosen, "selected_bands": selected_bands,
                "trajectory": trajectory, "parameters_long_expert": sum(p.numel() for p in expert.parameters()),
                "trainable_parameters_long_expert": sum(p.numel() for p in expert.parameters() if p.requires_grad),
            }
        write_json(status, {
            "status": "completed", "fold": fold, "seed": seed, "completed_at_utc": now(),
            "test_set_accessed": False, "config": asdict(config), "sources": sources,
            "c_freeze_sha256": C_FREEZE_SHA, "plan_sha256": PLAN_SHA, "base_hashes": item["base_hashes"],
            "runtime": evaluation_runtime(device), "methods": controls,
        })
    except BaseException as error:
        write_json(status, {
            "status": "failed", "failed_at_utc": now(), "error": str(error), "requires_review": True,
        })
        raise


def verified_training(output: Path) -> list[dict]:
    sources = source_records()
    records = []
    for fold, seed in PAIRS:
        path = pair_dir(output, fold, seed) / "training_status.json"
        record = read_json(path)
        require(
            (record["fold"], record["seed"]) == (fold, seed)
            and record["status"] == "completed" and record["test_set_accessed"] is False
            and record["c_freeze_sha256"] == C_FREEZE_SHA and record["plan_sha256"] == PLAN_SHA
            and record["sources"] == sources and set(record["methods"]) == set(METHODS),
            f"Incompatible G3 training receipt: {path}",
        )
        for method in record["methods"].values():
            for key in ("checkpoint", "initialization", "history", "stability"):
                verify_file(method[key])
        records.append({"receipt": file_record(path), **record})
    return records


def historical_sequences(args: argparse.Namespace) -> Path:
    return pinned(args.c_manifest.with_name("kernel_sequence_results.csv"), C_SEQUENCES_SHA)


def freeze(args: argparse.Namespace) -> None:
    c, _, _, _, _ = load_approved(args)
    check_source_hashes(c["evaluation_source_sha256"])
    reference = historical_sequences(args)
    records = verified_training(args.output)
    write_json(args.output / "g3_test_freeze.json", {
        "analysis_role": ROLE, "approval_commit": APPROVAL, "plan_sha256": PLAN_SHA,
        "c_freeze_sha256": C_FREEZE_SHA, "c_manifest_sha256": C_MANIFEST_SHA,
        "c_sequence_results_sha256": digest(reference), "sources": source_records(),
        "created_at_utc": now(), "training_runs": records, "models_frozen": True,
        "test_set_accessed": False, "methods": METHODS, "test_cells": 300,
        "mask_seeds": MASK_SEEDS, "frames": 128, "stride": 128, "batch_size": 32, "num_workers": 0,
        "c_metadata": c["metadata"], "c_motion_file_stat": c["motion_file_stat"], "c_ignore_list": c["ignore_list"],
        "c_split_by_fold": {run["fold"]: run["split"] for run in c["runs"]},
        "c_short_checkpoints": [{"fold": run["fold"], "seed": run["seed"], **run["short_checkpoint"]}
                                for run in c["runs"]],
    }, exclusive=True)


def test(args: argparse.Namespace) -> None:
    from revision_metrics import load_aist_smpl_scales

    c, manifest, cache, _, names = load_approved(args)
    freeze_path = args.output / "g3_test_freeze.json"
    frozen = read_json(freeze_path)
    freeze_sha = digest(freeze_path)
    records = verified_training(args.output)
    require(
        frozen["approval_commit"] == APPROVAL and frozen["plan_sha256"] == PLAN_SHA
        and frozen["c_freeze_sha256"] == C_FREEZE_SHA and frozen["c_manifest_sha256"] == C_MANIFEST_SHA
        and frozen["c_sequence_results_sha256"] == C_SEQUENCES_SHA
        and frozen["sources"] == source_records() and frozen["training_runs"] == records
        and frozen["models_frozen"] is True and frozen["test_set_accessed"] is False
        and (frozen["frames"], frozen["stride"], frozen["batch_size"], frozen["num_workers"]) == (128, 128, 32, 0)
        and frozen["mask_seeds"] == MASK_SEEDS and frozen["methods"] == list(METHODS)
        and frozen["test_cells"] == 300,
        "G3 test freeze differs from the complete approved grid",
    )
    for run in c["runs"]:
        verify_file(run["short_checkpoint"])
    check_source_hashes(c["evaluation_source_sha256"])
    historical_sequences(args)
    started = args.output / "g3_test_started.json"
    write_json(started, {"started_at_utc": now(), "freeze_sha256": freeze_sha}, exclusive=True)
    test_root = args.output / "test"
    receipts = {}
    cell_id = None
    try:
        for run, record in zip(c["runs"], records):
            fold, seed = run["fold"], run["seed"]
            device = approved_runtime(manifest, fold, seed)
            runtime = evaluation_runtime(device)
            require(record["runtime"] == runtime, "Frozen training/evaluation runtime differs")
            config = PilotConfig(seed=seed, frames=128, batch_size=32)
            indices = np.asarray(run["eligible_test_indices"], dtype=np.int64)
            require(names[indices].tolist() == run["eligible_test_sequences"], "C sequence order differs")
            dataset = RawWindowDataset(cache, indices, 128, mode="fixed", seed=seed, stride=128)
            loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
            zip_record = c["aist_motion_zip"]
            smpl_scales = {}
            if zip_record:
                archive = Path(zip_record["path"])
                require(archive.stat().st_size == zip_record["bytes"], "C SMPL archive size changed")
                smpl_scales = load_aist_smpl_scales(archive, run["eligible_test_sequences"])
            short = build_short_expert(Path(run["short_checkpoint"]["path"]), device)
            directory = pair_dir(test_root, fold, seed)
            directory.mkdir(parents=True, exist_ok=False)
            for method in METHODS:
                reference = record["methods"][method]
                expert, _ = build_long_expert("B3_K5")
                checkpoint = torch.load(verify_file(reference["checkpoint"]), map_location="cpu", weights_only=True)
                require(checkpoint["variant"] == method and checkpoint["config"] == record["config"]
                        and checkpoint["fractional_weight"] == 0.0, "Bad G3 checkpoint provenance")
                expert.load_state_dict(checkpoint["model"], strict=True)
                require(torch.equal(expert.backbone.memory.raw_beta,
                                    torch.zeros_like(expert.backbone.memory.raw_beta)), "Frozen beta changed")
                model = DurationAwareExpertRouter(short, expert).to(device).eval()
                pairing = {**run, "methods": record["methods"]}
                for condition, mask_seed in MASK_SEEDS.items():
                    path = directory / f"{method}-{condition}.json"
                    cell_id = str(path.relative_to(test_root))
                    write_json(path.with_suffix(".intent.json"), {
                        "started_at_utc": now(), "freeze_sha256": freeze_sha,
                    }, exclusive=True)
                    metrics, sequences = evaluate_detailed(
                        model, loader, dataset, condition, mask_seed, device, config,
                        extended_metrics=True, smpl_scales=smpl_scales,
                    )
                    del metrics["milliseconds_per_window"]
                    cell = {
                        "freeze_sha256": freeze_sha, "fold": fold, "seed": seed, "method": method,
                        "condition": condition, "mask_seed": mask_seed, "runtime": runtime,
                        "checkpoint_sha256": reference["checkpoint"]["sha256"],
                        "metrics": metrics, "sequences": sequences,
                    }
                    verify_cell(cell, pairing, method, condition, freeze_sha, expected_runtime=runtime)
                    write_json(path, cell)
                    receipts[cell_id] = digest(path)
                    print(f"test fold={fold} seed={seed} {method}/{condition} completed", flush=True)
                del model, expert
        require(len(receipts) == 300, "Incomplete G3 test grid")
        write_json(args.output / "g3_test_complete.json", {
            "freeze_sha256": freeze_sha, "completed_at_utc": now(), "cell_sha256": receipts,
        }, exclusive=True)
    except BaseException as error:
        write_json(args.output / "g3_test_failure.json", {
            "freeze_sha256": freeze_sha, "failed_at_utc": now(), "cell": cell_id,
            "completed_cells": len(receipts), "error": str(error), "requires_review": True,
        }, exclusive=True)
        raise


def training_table(records: list[dict]) -> list[dict]:
    rows = []
    for receipt in records:
        for method, record in receipt["methods"].items():
            stable = read_json(verify_file(record["stability"]))
            initial = read_json(verify_file(record["initialization"]))
            context = {
                "analysis_role": ROLE, "method": method, "fold": receipt["fold"], "seed": receipt["seed"],
                "epochs": record["epochs"], "selected_epoch": record["selected_epoch"],
                "uses_trained_k5_information": initial["uses_trained_k5_information"],
                "parameters_long_expert": record["parameters_long_expert"],
                "trainable_parameters_long_expert": record["trainable_parameters_long_expert"],
                "finite_optimizer_steps": stable["finite_optimizer_steps"],
                "minimum_amp_scale": stable["minimum_amp_scale"], "training_status": stable["status"],
            }
            for stage in record["trajectory"]:
                epoch = stage["epoch"]
                for band in stage["bands"]:
                    rows.append({
                        **context, "epoch": epoch, "selected": epoch == record["selected_epoch"],
                        **{key: band[key] for key in ("band", "beta", "lambda", "mean_lag_frames", "zero_lag_mass")},
                    })
    return rows


def summarize(args: argparse.Namespace) -> None:
    from g3_k4l_summary import comparison_rows

    c, _, _, _, _ = load_approved(args)
    freeze_path = args.output / "g3_test_freeze.json"
    frozen = read_json(freeze_path)
    complete = read_json(args.output / "g3_test_complete.json")
    records = verified_training(args.output)
    require(not (args.output / "g3_test_failure.json").exists()
            and frozen["training_runs"] == records and complete["freeze_sha256"] == digest(freeze_path),
            "G3 test is incomplete or training receipts have changed")
    candidates = []
    test_root = args.output / "test"
    expected_paths = {
        str(pair_dir(test_root, fold, seed).joinpath(f"{method}-{condition}.json").relative_to(test_root))
        for (fold, seed), method, condition in product(PAIRS, METHODS, MASK_SEEDS)
    }
    require(set(complete["cell_sha256"]) == expected_paths, "G3 test cell receipts differ from frozen grid")
    for relative, checksum in sorted(complete["cell_sha256"].items()):
        cell = read_json(pinned(test_root / relative, checksum))
        common = {key: cell[key] for key in ("fold", "seed", "method", "condition", "mask_seed")}
        candidates.extend({**common, **row} for row in cell["sequences"])
    groups = {
        sequence: choreography_group(sequence)[1]
        for run in c["runs"] for sequence in run["eligible_test_sequences"]
    }
    require(len(groups) == 1363 and len(set(groups.values())) == 197, "C sequence/group counts changed")
    with historical_sequences(args).open(encoding="utf-8", newline="") as handle:
        reference = (row for row in csv.DictReader(handle) if row["method"] == "B3_K5")
        comparisons = comparison_rows(reference, candidates, groups)
    out = args.output / "publication"
    out.mkdir(exist_ok=False)
    table = out / "g3_k4l_post_hoc.csv"
    trajectory = out / "g3_k4l_training_post_hoc.csv"
    rows = training_table(records)
    save_results(table, comparisons)
    save_results(trajectory, rows)
    training_evidence = [
        {
            "fold": record["fold"], "seed": record["seed"], "base_checkpoint_sha256": record["base_hashes"],
            "receipt_sha256": record["receipt"]["sha256"], "config": record["config"], "runtime": record["runtime"],
            "methods": {
                name: {
                    "checkpoint_sha256": method["checkpoint"]["sha256"],
                    "initialization": read_json(verify_file(method["initialization"])),
                    "initialization_sha256": method["initialization"]["sha256"],
                    "history_sha256": method["history"]["sha256"], "stability_sha256": method["stability"]["sha256"],
                    "selected_epoch": method["selected_epoch"], "epochs": method["epochs"],
                }
                for name, method in record["methods"].items()
            },
        }
        for record in records
    ]
    write_json(out / "g3_k4l_manifest_post_hoc.json", {
        "analysis_role": ROLE, "approval_commit": APPROVAL, "plan_sha256": PLAN_SHA,
        "c_freeze_sha256": C_FREEZE_SHA, "c_manifest_sha256": C_MANIFEST_SHA,
        "c_sequence_results_sha256": C_SEQUENCES_SHA, "sources": frozen["sources"],
        "freeze_sha256": complete["freeze_sha256"], "test_completion_sha256": digest(args.output / "g3_test_complete.json"),
        "training_test_set_accessed": False, "g3_test_set_accessed": True,
        "complete_test_cells": len(expected_paths), "test_cell_receipt_sha256": complete["cell_sha256"],
        "test_failure_count": 0, "test_conditions": MASK_SEEDS, "test_settings": {
            key: frozen[key] for key in ("frames", "stride", "batch_size", "num_workers")
        },
        "training_settings": {
            "train_windows_per_sequence": 2, "validation_max_windows_per_sequence": 3, "num_workers": 0,
            "amp": True, "amp_dtype": "torch.float16", "memory_lr_multiplier": 10.0,
            "max_epochs": 8, "patience": 4, "minimum_improvement": 1e-5,
        },
        "training_evidence": training_evidence,
        "split_record_sha256_by_fold": {str(run["fold"]): digest_split(run["split"]) for run in c["runs"] if run["seed"] == PAIRS[0][1]},
        "c_metadata_sha256": c["metadata"]["sha256"], "c_ignore_list_sha256": c["ignore_list"]["sha256"],
        "comparison_rows": len(comparisons), "trajectory_rows": len(rows),
        "output_sha256": {path.name: digest(path) for path in (table, trajectory)},
    }, exclusive=True)
    print(f"Published {len(comparisons)} comparisons and {len(rows)} training-band records to the run directory.", flush=True)


def digest_split(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def run_all(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=False)
    logs = args.output / "logs"
    logs.mkdir()
    queue = args.output / "g3_queue.json"
    prefix = [
        sys.executable, "-B", __file__, "--output", str(args.output), "--plan", str(args.plan),
        "--c-freeze", str(args.c_freeze), "--c-manifest", str(args.c_manifest),
    ]
    completed_pairs = []
    stage = "preflight"

    def run_command(label: str, *argv: str) -> None:
        with (logs / f"{label}.log").open("x", encoding="utf-8") as log:
            subprocess.run([*prefix, *argv], stdout=log, stderr=subprocess.STDOUT, check=True)

    def status(state: str, **extra: object) -> None:
        write_json(queue, {"status": state, "stage": stage, "updated_at_utc": now(),
                           "completed_pairs": sorted(completed_pairs), "workers": args.workers, **extra})

    try:
        status("running")
        run_command("preflight", "preflight")
        stage = "training"
        status("running")
        pending = iter(PAIRS)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            active = {}

            def submit(pair: tuple[int, int]) -> None:
                fold, seed = pair
                future = pool.submit(run_command, f"train-fold{fold}-seed{seed}",
                                     "train", "--fold", str(fold), "--seed", str(seed))
                active[future] = pair

            for _ in range(args.workers):
                submit(next(pending))
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
                    completed_pairs.append(active.pop(future))
                for _ in done:
                    pair = next(pending, None)
                    if pair is not None:
                        submit(pair)
                status("running", active_pairs=sorted(active.values()))
        for stage in ("freeze", "test", "summarize"):
            status("running")
            run_command(stage, stage)
        status("completed")
    except BaseException as error:
        status("failed", error=str(error), requires_review=True)
        raise


def preflight(args: argparse.Namespace) -> None:
    c, manifest, cache, ignore_list, names = load_approved(args)
    check_source_hashes(c["evaluation_source_sha256"])
    device = approved_runtime(manifest, *PAIRS[0])
    for run in c["runs"]:
        source = base_inputs(run, cache, ignore_list, names)
        reference, _ = build_long_expert("B3_K5")
        original_bands = kernel_statistics(reference)
        require(not load_checkpoint(reference, source["k5"])["missing"], "Incomplete K5 state")
        for bands in (original_bands, kernel_statistics(reference)):
            expert, _ = build_long_expert("B3_K5")
            initialize_control(expert.to(device), bands)
    print("Verified 15 base pairs, 30 matched initializations and frozen CUDA runtime. Test motions unopened.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--c-freeze", required=True, type=Path)
    parser.add_argument("--c-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight").set_defaults(run=preflight)
    training = commands.add_parser("train")
    training.add_argument("--fold", required=True, type=int, choices=range(5))
    training.add_argument("--seed", required=True, type=int, choices=sorted({seed for _, seed in PAIRS}))
    training.set_defaults(run=train)
    commands.add_parser("freeze").set_defaults(run=freeze)
    commands.add_parser("test").set_defaults(run=test)
    commands.add_parser("summarize").set_defaults(run=summarize)
    supervisor = commands.add_parser("run")
    supervisor.add_argument("--workers", type=int, choices=(1, 2), default=2)
    supervisor.set_defaults(run=run_all)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.run(args)


if __name__ == "__main__":
    main()
