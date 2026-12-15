"""Run the approved H1 inner-fold development screen."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import torch

from baseline_test import environment, verify_motions
from baseline_train import load_method, select_epoch
from bridge_ablation import MASK_SEEDS, TRAINING_SEEDS
from fractional_screen import build_long_expert, build_short_expert, load_checkpoint
from kernel_test import digest, evaluation_runtime, file_record, now, read_json, source_hashes, verify_file, write_json
from pilot import DurationAwareExpertRouter, PilotConfig, evaluate_method, make_mask, seed_everything
from raw_suite import RawWindowDataset, make_train_val_loaders
from revision_splits import revision_split

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/revision/analysis_plans/H1.md"
APPROVAL = "56fc79e3b0c145d86862b63ea297406afb8f820f"
REVIEW = "https://github.com/Casey-sketch-cyber/Multi-Band-Fractional-Memory/pull/57#issuecomment-7686277988"
PLAN_SHA = "d9ca302350ca5b6acc4c2cc16a21051d7ed04a47fc2e6e4f6208f0b72dba39fb"
D1B_SHA = "f7b002cf8b8252c711898c759eeefa3218b051fb027e415354373150a4f8e994"
C_SHA = "bfae4b572501c6fd588993c6069ffa292db03bd40c51138afe6a06057972a010"
G4_SHA = "ca21147136c7a0e29b72d02c4ca37ab1420ed747a34e6bd13668f5087ae26a9c"
METHODS = ("patch_transformer", "saits")
ARMS = ("e", "eb")
FOLD = 0
ROLE = "development"
CANDIDATE_ID = "lr3e-4-e100"
RUNTIME = {
    "device_type": "cuda",
    "device_name": "NVIDIA RTX A6000",
    "pytorch": "2.6.0+cu124",
    "cuda": "12.4",
    "cudnn": 90100,
    "default_dtype": "torch.float32",
    "autocast_enabled": False,
    "matmul_allow_tf32": False,
    "cudnn_allow_tf32": True,
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    "cpu_threads": 2,
}
ADDED_PARAMETERS = {"patch_transformer": 5763, "saits": 78339}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def pinned(path: Path, expected: str) -> dict:
    require(digest(path) == expected, f"Unexpected SHA-256: {path.name}")
    return read_json(path)


def json_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def config_for(seed: int) -> PilotConfig:
    return PilotConfig(seed=seed, batch_size=16, epochs=300, learning_rate=3e-4)


def fold_zero(freeze: dict) -> dict[int, dict]:
    records = [run for run in freeze["runs"] if run["fold"] == FOLD]
    by_seed = {run["seed"]: run for run in records}
    require(len(records) == len(TRAINING_SEEDS) and set(by_seed) == set(TRAINING_SEEDS), "Bad fold 0 seed coverage")
    return by_seed


def verify_references(args: argparse.Namespace) -> tuple[Path, dict, dict, dict, dict]:
    """Read only frozen receipts and cache metadata, with no motion window access."""
    require(digest(PLAN) == PLAN_SHA, "H1 plan differs from the approved merge")
    baseline = pinned(args.d1b_freeze, D1B_SHA)
    kernel = pinned(args.c_freeze, C_SHA)
    g4 = pinned(args.g4_inputs, G4_SHA)
    dependencies = environment()
    require(dependencies == baseline["dependencies"] and dependencies["pypots"] == "1.5",
            "D1b package versions differ")
    for frozen in (baseline, kernel):
        require(frozen["models_frozen"] is True and frozen["test_set_accessed"] is False
                and (frozen["frames"], frozen["stride"], frozen["batch_size"], frozen["num_workers"]) == (128, 128, 32, 0)
                and frozen["training_seeds"] == list(TRAINING_SEEDS) and frozen["mask_seeds"] == MASK_SEEDS,
                "Unexpected frozen reference grid")
        verify_motions(frozen)
    require(kernel["proposed_method"] == "B3_K5", "Expected the frozen ECB-TGL reference")
    require(baseline["metadata"] == kernel["metadata"] and baseline["ignore_list"] == kernel["ignore_list"]
            and baseline["raw_cache_dir"] == kernel["raw_cache_dir"], "Reference data lineage differs")
    require(g4["d1b_freeze"]["sha256"] == D1B_SHA and g4["mask_seeds"] == MASK_SEEDS,
            "G4 validation receipt does not bind the expected D1b freeze")

    cache = Path(baseline["raw_cache_dir"])
    meta = verify_file(baseline["metadata"])
    require(meta.resolve() == (cache / "metadata.npz").resolve(), "Unexpected cache metadata path")
    ignore = verify_file(baseline["ignore_list"])
    with np.load(meta, allow_pickle=False) as metadata:
        splits, fold = revision_split(metadata["names"].astype(str), FOLD, ignore)
    primary = ROOT / "fractional_motion_repair/results/revision/splits/primary/fold0.json"
    require(read_json(primary) == fold and g4["folds"]["0"]["split_sha256"] == json_hash(fold),
            "Fold 0 differs from G4 and published primary split")
    require(not set(splits["train"]).intersection(splits["val"])
            and not set(splits["test"]).intersection(splits["train"])
            and not set(splits["test"]).intersection(splits["val"]), "An H1 data split overlaps a test sequence")
    allowed = {name: splits[name] for name in ("train", "val")}
    baseline_runs, kernel_runs = fold_zero(baseline), fold_zero(kernel)
    for seed in TRAINING_SEEDS:
        b, c = baseline_runs[seed], kernel_runs[seed]
        require(b["split"] == c["split"] == fold, f"Frozen training split differs for seed {seed}")
        for method in METHODS:
            selected = baseline["selected_configs"][method]
            require(selected["candidate_id"] == CANDIDATE_ID and selected["epochs"] == 300
                    and selected["patience"] == 10 and selected["learning_rate"] == 3e-4,
                    f"D1b selected configuration differs for {method}")
            record = b["methods"][method]
            verify_file(record["checkpoint"])
            require(1 <= record["selected_epoch"] <= record["trained_epochs"] <= 300, "Unexpected D1b epoch")
            evidence = [verify_file(item) for item in record["evidence"]]
            historical = read_json(evidence[2])
            require(read_json(evidence[0]) == fold and historical["config"] == asdict(config_for(seed))
                    and historical["candidate_id"] == CANDIDATE_ID and historical["patience"] == 10
                    and historical["training_runtime"] == RUNTIME
                    and historical["test_set_accessed"] is False and historical["amp"] is True,
                    f"D1b training receipt differs for {method}/{seed}")
        verify_file(c["short_checkpoint"])
        verify_file(c["methods"]["B3_K5"]["checkpoint"])
    validation = validation_dataset(cache, allowed["val"])
    binding = {
        "analysis_role": ROLE, "test_set_accessed": False, "fold": FOLD,
        "approval": {"merge_commit": APPROVAL, "review_url": REVIEW, "plan_sha256": PLAN_SHA},
        "execution": {"kind": "development_amp_replay", "independent_review": False,
                      "recovery_note_sha256": digest(PLAN.with_name("H1_AMP.md"))},
        "source_sha256": source_hashes(), "dependencies": dependencies,
        "d1b_freeze_sha256": D1B_SHA, "c_freeze_sha256": C_SHA, "g4_validated_inputs_sha256": G4_SHA,
        "cache_metadata_sha256": baseline["metadata"]["sha256"], "ignore_list_sha256": baseline["ignore_list"]["sha256"],
        "split_sha256": json_hash(fold), "window_order_sha256": json_hash(validation.records),
        "validation_sequences": len(allowed["val"]), "validation_windows": len(validation),
        "mask_seeds": MASK_SEEDS, "seed_grid": list(TRAINING_SEEDS),
        "reference_checkpoints": [
            {
                "seed": seed,
                **{method: {
                    "sha256": baseline_runs[seed]["methods"][method]["checkpoint"]["sha256"],
                    "selected_epoch": baseline_runs[seed]["methods"][method]["selected_epoch"],
                } for method in METHODS},
                "ecb_tgl": {
                    "long_sha256": kernel_runs[seed]["methods"]["B3_K5"]["checkpoint"]["sha256"],
                    "short_sha256": kernel_runs[seed]["short_checkpoint"]["sha256"],
                },
            } for seed in TRAINING_SEEDS
        ],
    }
    return cache, allowed, baseline_runs, kernel_runs, binding


def validation_dataset(cache: Path, indices: np.ndarray) -> RawWindowDataset:
    dataset = RawWindowDataset(cache, indices, 128, mode="fixed", seed=TRAINING_SEEDS[0], stride=128)
    require(len(indices) == 150 and len(dataset) == 938
            and {sequence for sequence, _ in dataset.records} == set(indices.tolist()), "G4 validation window roster differs")
    return dataset


def checked_inputs(args: argparse.Namespace):
    cache, allowed, baseline, kernel, binding = verify_references(args)
    require(binding == read_json(args.output / "h1_inputs.json"), "H1 input bindings changed after launch")
    return cache, allowed, baseline, kernel, binding


def certified_device(seed: int) -> torch.device:
    torch.set_num_threads(2)
    seed_everything(seed)
    device = torch.device("cuda")
    actual = evaluation_runtime(device)
    require(actual == RUNTIME, f"H1 runtime differs from D1b: {actual}")
    return device


def probe(args: argparse.Namespace) -> None:
    from h1_models import smoke_h1_models

    device = certified_device(TRAINING_SEEDS[0])
    tensor = torch.tensor([1., 2., 3.], device=device)
    torch.cuda.synchronize()
    require(tensor.sum().item() == 6., "CUDA allocation or synchronization probe failed")
    smoke_h1_models(device=device)
    torch.cuda.synchronize()
    print(json.dumps(RUNTIME), flush=True)


def pair_dir(output: Path, method: str, arm: str, seed: int) -> Path:
    return output / "train" / f"{method}_{arm}" / f"seed{seed}"


def after_epoch(model) -> list[dict]:
    bands = model.band_diagnostics()
    for row in bands:
        require(all(isinstance(value, (int, float)) and math.isfinite(value)
                    for value in row.values()), "Nonfinite kernel-band diagnostics")
    return bands


def initial_backbone_sha256(model: torch.nn.Module) -> str:
    """Bind inherited tensors before any optimization, excluding H1-only weights."""
    fingerprint = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if name.startswith("backbone.") and not name.endswith(".boundary_weight"):
            tensor = value.detach().cpu().contiguous()
            fingerprint.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
            fingerprint.update(tensor.numpy().tobytes())
    return fingerprint.hexdigest()


def step_with_amp(model, optimizer, scaler) -> dict | None:
    """Match D1b's GradScaler policy while distinguishing an overflow from a bad norm."""
    scaler.unscale_(optimizer)
    parameters = [p for p in model.parameters() if p.grad is not None]
    require(bool(parameters), "Missing gradients")
    norm = torch.nn.utils.get_total_norm([p.grad for p in parameters])
    if torch.isfinite(norm):
        torch.nn.utils.clip_grads_with_norm_(parameters, 1.0, norm)
        scaler.step(optimizer)
        scaler.update()
        return None

    # A finite-gradient reduction overflow would not be caught by GradScaler.
    bad = [name for name, p in model.named_parameters()
           if p.grad is not None and not torch.isfinite(p.grad).all()]
    require(scaler.is_enabled() and bad, "Nonfinite gradient norm without an AMP overflow")
    before = scaler.get_scale()

    def fail_on_update(*_):
        raise FloatingPointError("Optimizer tried to apply a nonfinite gradient")

    guard = optimizer.register_step_pre_hook(fail_on_update)
    try:
        scaler.step(optimizer)
        scaler.update()
    finally:
        guard.remove()
    after = scaler.get_scale()
    require(math.isfinite(before) and 0 < after < before, "AMP failed to reduce the loss scale")
    require(all(torch.isfinite(p).all() for p in model.parameters()), "Nonfinite parameters after AMP skip")
    return {"scale_before": before, "scale_after": after, "gradient_tensors": bad}


def train(args: argparse.Namespace) -> None:
    from h1_models import build_h1_model

    cache, allowed, _, _, binding = checked_inputs(args)
    method, arm, seed = args.method, args.arm, args.seed
    config = config_for(seed)
    device = certified_device(seed)
    train_loader, val_loader = make_train_val_loaders(cache, allowed, config, 2, 3, False, num_workers=0)
    model = build_h1_model(method, arm).to(device)
    initialization_sha256 = initial_backbone_sha256(model)
    decay = model.raw_decay
    groups = [{"params": [p for p in model.parameters() if p is not decay], "lr": config.learning_rate}]
    if decay is not None:
        groups.append({"params": [decay], "lr": config.learning_rate * 10})
    optimizer = torch.optim.AdamW(groups, lr=config.learning_rate, weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda")
    generator = torch.Generator().manual_seed(seed + 17)

    directory = pair_dir(args.output, method, arm, seed)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "training_intent.json", {
        "analysis_role": ROLE, "test_set_accessed": False, "method": method, "arm": arm, "seed": seed,
        "config": asdict(config), "patience": 10, "training_mask_seed": seed + 17,
        "initial_backbone_sha256": initialization_sha256,
        "selection_mask_seed": seed + 1000, "selection_condition": "mixed", "amp": True, "runtime": RUNTIME,
        "inputs_sha256": digest(args.output / "h1_inputs.json"), "started_at_utc": now(),
    }, exclusive=True)

    history, best_state, best_score, stale = [], None, math.inf, 0
    selected_bands = []
    amp_skips = []
    started = now()
    write_json(directory / "initial_bands.json", {"bands": after_epoch(model)}, exclusive=True)
    for epoch in range(1, config.epochs + 1):
        train_loader.dataset.set_epoch(epoch)
        model.train()
        loss_sum, windows = 0.0, 0
        for batch, target in enumerate(train_loader, start=1):
            target = target.to(device, non_blocking=True)
            mask = make_mask(len(target), target.shape[1], target.shape[2], "train", generator).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = model.training_loss(target, mask, config)
            require(bool(torch.isfinite(loss)), f"Nonfinite training loss at epoch {epoch}")
            scaler.scale(loss).backward()
            skipped = step_with_amp(model, optimizer, scaler)
            if skipped is not None:
                event = {"epoch": epoch, "batch": batch, **skipped}
                amp_skips.append(event)
                print(json.dumps({"amp_skipped_update": event}), flush=True)
            loss_sum += float(loss.detach()) * len(target)
            windows += len(target)
        require(sum(item["epoch"] == epoch for item in amp_skips) < len(train_loader),
                f"No finite optimization step at epoch {epoch}")
        score = float(evaluate_method(model, val_loader, "mixed", seed + 1000, device, warmup=False)["mpjpe"])
        require(math.isfinite(score) and windows > 0, f"Bad validation score or support at epoch {epoch}")
        bands = after_epoch(model)
        history.append({"epoch": epoch, "train_loss": loss_sum / windows, "val_mpjpe": score,
                        "windows": windows, "kernel_bands": bands,
                        "learning_rates": [group["lr"] for group in optimizer.param_groups]})
        write_json(directory / "history.json", {"epochs": history})
        print(json.dumps(history[-1], allow_nan=False), flush=True)
        if score < best_score - 1e-6:
            best_score, stale = score, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            selected_bands = bands
        else:
            stale += 1
        if stale >= 10:
            break

    require(best_state is not None and all(torch.isfinite(value).all() for value in best_state.values()),
            "Missing or nonfinite selected state")
    require(binding["source_sha256"] == source_hashes(), "Training source changed")
    path = directory / "best.pt"
    torch.save({"model": best_state, "config": asdict(config), "method": method, "arm": arm}, path)
    selected = select_epoch(history)
    require(selected["val_mpjpe"] == best_score and selected["kernel_bands"] == selected_bands,
            "Checkpoint selection differs from the D1b rule")
    write_json(directory / "complete.json", {
        "analysis_role": ROLE, "test_set_accessed": False, "method": method, "arm": arm, "seed": seed,
        "checkpoint": file_record(path), "history": file_record(directory / "history.json"),
        "initial_bands": file_record(directory / "initial_bands.json"),
        "intent": file_record(directory / "training_intent.json"),
        "selected_epoch": selected["epoch"], "trained_epochs": len(history), "amp_skips": amp_skips,
        "initial_backbone_sha256": initialization_sha256,
        "selected_val_mpjpe": best_score, "selected_bands": selected_bands,
        "parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "runtime": RUNTIME, "started_at_utc": started, "completed_at_utc": now(),
    }, exclusive=True)


def verify_completion(args: argparse.Namespace, method: str, arm: str, seed: int) -> dict:
    directory = pair_dir(args.output, method, arm, seed)
    receipt_path = directory / "complete.json"
    receipt = read_json(receipt_path)
    require((receipt["method"], receipt["arm"], receipt["seed"], receipt["test_set_accessed"])
            == (method, arm, seed, False) and receipt["runtime"] == RUNTIME,
            f"Bad H1 completion receipt for {method}/{arm}/{seed}")
    for key in ("checkpoint", "history", "initial_bands", "intent"):
        require(verify_file(receipt[key]).resolve().parent == directory.resolve(), "Receipt points outside its completed run")
    intent = read_json(Path(receipt["intent"]["path"]))
    history = read_json(Path(receipt["history"]["path"]))["epochs"]
    require(intent["inputs_sha256"] == digest(args.output / "h1_inputs.json")
            and len(history) == receipt["trained_epochs"]
            and [row["epoch"] for row in history] == list(range(1, len(history) + 1))
            and (intent["method"], intent["arm"], intent["seed"], intent["test_set_accessed"]) == (method, arm, seed, False),
            "H1 training evidence and grid differ")
    selected = select_epoch(history)
    epochs = config_for(seed).epochs
    lag = len(history) - selected["epoch"]
    require(1 <= selected["epoch"] <= len(history) <= epochs and 0 <= lag <= 10
            and (len(history) == epochs or lag == 10)
            and intent["config"] == asdict(config_for(seed)) and intent["patience"] == 10
            and intent["runtime"] == RUNTIME and intent["amp"] is True
            and intent["initial_backbone_sha256"] == receipt["initial_backbone_sha256"],
            "H1 training did not follow the registered epoch, initialization, or runtime bounds")
    require((selected["epoch"], selected["val_mpjpe"], selected["kernel_bands"])
            == (receipt["selected_epoch"], receipt["selected_val_mpjpe"], receipt["selected_bands"]),
            "H1 selected checkpoint receipt differs from its validation history")
    return {"receipt_sha256": digest(receipt_path), **receipt}


def ecb_model(record: dict, device: torch.device) -> tuple[torch.nn.Module, str]:
    short_path = verify_file(record["short_checkpoint"])
    long_record = record["methods"]["B3_K5"]["checkpoint"]
    long_path = verify_file(long_record)
    short = build_short_expert(short_path, device)
    long, _ = build_long_expert("B3_K5")
    require(not load_checkpoint(long, long_path)["missing"], "Incomplete B3_K5 state")
    return DurationAwareExpertRouter(short, long).to(device).eval(), json_hash({
        "short_checkpoint_sha256": record["short_checkpoint"]["sha256"],
        "long_checkpoint_sha256": long_record["sha256"],
    })


def score(args: argparse.Namespace) -> None:
    from h1_models import build_h1_model
    from h1_screen import score_model

    cache, allowed, baseline, kernel, _ = checked_inputs(args)
    dataset = validation_dataset(cache, allowed["val"])
    device = certified_device(args.seed)
    method = args.method
    if method == "ecb_tgl":
        model, sha = ecb_model(kernel[args.seed], device)
    elif method in METHODS:
        reference = baseline[args.seed]["methods"][method]["checkpoint"]
        model = load_method(method, config_for(args.seed), verify_file(reference), device)
        sha = reference["sha256"]
    else:
        backbone, arm = method.rsplit("_", 1)
        receipt = verify_completion(args, backbone, arm, args.seed)
        checkpoint = verify_file(receipt["checkpoint"])
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        require((payload["method"], payload["arm"], payload["config"]) == (backbone, arm, asdict(config_for(args.seed))),
                "Invalid H1 selected checkpoint payload")
        model = build_h1_model(backbone, arm).to(device).eval()
        model.load_state_dict(payload["model"], strict=True)
        sha = receipt["checkpoint"]["sha256"]
    score_model(model, dataset, method=method, seed=args.seed, device=device,
                output_dir=args.output / "validation", checkpoint_sha256=sha,
                allowed_sequence_indices=allowed["val"])


def publish(args: argparse.Namespace) -> None:
    from h1_screen import summarize_scores

    _, _, baseline, kernel, binding = checked_inputs(args)
    records = []
    checkpoint_hashes = {
        f"{method}/{seed}": baseline[seed]["methods"][method]["checkpoint"]["sha256"]
        for method, seed in product(METHODS, TRAINING_SEEDS)
    }
    checkpoint_hashes.update({
        f"ecb_tgl/{seed}": json_hash({
            "short_checkpoint_sha256": kernel[seed]["short_checkpoint"]["sha256"],
            "long_checkpoint_sha256": kernel[seed]["methods"]["B3_K5"]["checkpoint"]["sha256"],
        }) for seed in TRAINING_SEEDS
    })
    initializations = {}
    for method, arm, seed in product(METHODS, ARMS, TRAINING_SEEDS):
        run = verify_completion(args, method, arm, seed)
        historical = baseline[seed]["methods"][method]["checkpoint"]
        original_model = load_method(method, config_for(seed), verify_file(historical), torch.device("cpu"))
        base_parameters = sum(parameter.numel() for parameter in original_model.parameters() if parameter.requires_grad)
        require(run["parameters"] - base_parameters == (ADDED_PARAMETERS[method] if arm == "eb" else 0),
                f"Unexpected parameter count for {method}/{arm}")
        checkpoint_hashes[f"{method}_{arm}/{seed}"] = run["checkpoint"]["sha256"]
        initial_sha = run["initial_backbone_sha256"]
        require(initializations.setdefault((method, seed), initial_sha) == initial_sha,
                f"H1 initialization differs across arms for {method}/{seed}")
        records.append(run)
    out = args.output / "publication"
    out.mkdir(exist_ok=False)
    verification = summarize_scores(args.output / "validation", out)
    require(verification["validation_window_order_sha256"] == binding["window_order_sha256"]
            and verification["screen_checkpoint_sha256_by_method_seed"] == checkpoint_hashes,
            "H1 validation receipts differ from the frozen window order or approved checkpoints")
    trajectory = out / "h1_screen_training_post_hoc.csv"
    rows = []
    for record in records:
        common = {field: record[field] for field in
                  ("analysis_role", "method", "arm", "seed", "trained_epochs", "selected_epoch", "parameters")}
        initial = read_json(Path(record["initial_bands"]["path"]))["bands"]
        history = read_json(Path(record["history"]["path"]))["epochs"]
        for epoch in [{"epoch": 0, "train_loss": "", "val_mpjpe": "", "kernel_bands": initial}, *history]:
            for band in epoch["kernel_bands"] or [{}]:
                rows.append({**common, "epoch": epoch["epoch"], "train_loss": epoch["train_loss"],
                             "val_mpjpe": epoch["val_mpjpe"], "band": band.get("band", ""),
                             "lambda": band.get("lambda", ""), "mean_lag_frames": band.get("mean_lag_frames", ""),
                             "effective_support_frames": band.get("effective_support_frames", ""),
                             "last_tap_weight": band.get("last_tap_weight", "")})
    with trajectory.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "h1_screen_manifest_post_hoc.json", {
        **binding, "validation_summary": verification, "test_set_accessed": False, "training_runs": [
            {
                **{key: record[key] for key in ("method", "arm", "seed", "parameters", "selected_epoch",
                                               "trained_epochs", "selected_val_mpjpe", "selected_bands",
                                               "receipt_sha256", "runtime", "started_at_utc", "completed_at_utc", "amp_skips",
                                               "initial_backbone_sha256")},
                **{f"{key}_sha256": record[key]["sha256"] for key in ("checkpoint", "history", "initial_bands", "intent")},
            } for record in records
        ],
        "boundary_kernel": {
            "taps": 6, "max_lag_frames": 5, "initial_mean_lag_frames": [0.04, 0.20, 0.52],
            "rate_multiplier": 10, "diagnostic_support_threshold": 1e-6,
            "note": "Truncated exponential kernel. Check selected bands for mass near the imposed 5-frame boundary.",
        },
        "selection_and_screen_reuse_validation_sequences": True,
        "trajectory_rows": len(rows), "trajectory_sha256": digest(trajectory),
    }, exclusive=True)
    print(json.dumps(verification, ensure_ascii=False), flush=True)


def run_all(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=False)
    logs = args.output / "logs"
    logs.mkdir()
    status_file = args.output / "status.json"
    phase = "preflight"
    trained, scored = [], []
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    exp = [sys.executable, "-B", __file__, "--d1b-freeze", str(args.d1b_freeze),
           "--c-freeze", str(args.c_freeze), "--g4-inputs", str(args.g4_inputs), "--output", str(args.output)]

    def status(state, **fields):
        write_json(status_file, {
            "state": state, "stage": phase, "analysis_role": ROLE, "test_set_accessed": False,
            "trained": sorted(trained), "scored": sorted(scored), "updated_at_utc": now(), **fields,
        })

    def child(label, gpu, *cmd):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        with (logs / f"{label}.log").open("x", encoding="utf-8") as log:
            subprocess.run([*exp, *map(str, cmd)], check=True, env=env, stdout=log, stderr=subprocess.STDOUT)

    def run_grid(grid, completed, command):
        """Start a fresh process per GPU job and stop scheduling on any failure."""
        todo = iter(grid)
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            active = {}

            def submit(gpu):
                item = next(todo, None)
                if item is not None:
                    label = f"{phase}-" + "-".join(map(str, item))
                    active[pool.submit(child, label, gpu, *command(*item))] = (gpu, item)

            for gpu in args.gpus:
                submit(gpu)
            status("running", active=[item for _, item in active.values()])
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                error = None
                available = []
                for future in done:
                    gpu, item = active.pop(future)
                    try:
                        future.result()
                    except Exception as caught:
                        error = caught
                    else:
                        completed.append(item)
                        available.append(gpu)
                if error is not None:
                    for future, (_, item) in active.items():
                        if future.exception() is None:
                            completed.append(item)
                    raise error
                for gpu in available:
                    submit(gpu)
                status("running", active=[item for _, item in active.values()])

    try:
        status("running")
        smi = "/usr/lib/wsl/lib/nvidia-smi"
        inventory = subprocess.check_output([smi], text=True)
        current = subprocess.check_output([smi, "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        (logs / "nvidia-smi-before.log").write_text(inventory, encoding="utf-8")
        require(not current, "An existing CUDA compute process is present")
        require(len(args.gpus) == len(set(args.gpus)), "Physical GPU choices must be unique")
        *_, binding = verify_references(args)
        write_json(args.output / "h1_inputs.json", binding, exclusive=True)
        for gpu in args.gpus:
            child(f"probe-gpu{gpu}", gpu, "probe")
        phase = "training"
        run_grid(product(METHODS, ARMS, TRAINING_SEEDS), trained,
                 lambda method, arm, seed: ("train", "--method", method, "--arm", arm, "--seed", seed))
        phase = "validation"
        models = (*METHODS, "ecb_tgl", *(f"{method}_{arm}" for method, arm in product(METHODS, ARMS)))
        run_grid(product(models, TRAINING_SEEDS), scored,
                 lambda method, seed: ("score", "--method", method, "--seed", seed))
        phase = "publication"
        status("running")
        child("publication", args.gpus[0], "publish")
        status("completed")
    except BaseException as error:
        status("failed", requires_review=True, error=str(error))
        raise


@contextmanager
def pypots_run_cache(output: Path):
    """Redirect the PyPOTS 1.5/tsdb configuration on its first import."""
    from unittest.mock import patch

    directory = output / "runtime_cache"
    (directory / ".pypots" / "tsdb").mkdir(parents=True, exist_ok=True)
    expanduser = os.path.expanduser

    def expand_tsdb_home(path: str) -> str:
        if path == "~" and sys._getframe(1).f_globals.get("__name__") == "tsdb.utils.config":
            return str(directory)
        return expanduser(path)

    with patch("os.path.expanduser", expand_tsdb_home):
        yield


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d1b-freeze", type=Path, required=True)
    parser.add_argument("--c-freeze", type=Path, required=True)
    parser.add_argument("--g4-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(required=True)
    commands.add_parser("probe").set_defaults(function=probe)
    training = commands.add_parser("train")
    training.add_argument("--method", choices=METHODS, required=True)
    training.add_argument("--arm", choices=ARMS, required=True)
    training.add_argument("--seed", type=int, choices=TRAINING_SEEDS, required=True)
    training.set_defaults(function=train)
    validation = commands.add_parser("score")
    validation.add_argument("--method", choices=(*METHODS, "ecb_tgl",
                             *(f"{method}_{arm}" for method, arm in product(METHODS, ARMS))), required=True)
    validation.add_argument("--seed", type=int, choices=TRAINING_SEEDS, required=True)
    validation.set_defaults(function=score)
    commands.add_parser("publish").set_defaults(function=publish)
    supervisor = commands.add_parser("run")
    supervisor.add_argument("--gpus", type=int, nargs="+", choices=(0, 1), default=[0, 1])
    supervisor.set_defaults(function=run_all)
    args = parser.parse_args()
    for attr in ("d1b_freeze", "c_freeze", "g4_inputs", "output"):
        setattr(args, attr, getattr(args, attr).resolve())
    if args.function is run_all:
        args.function(args)
    else:
        require(args.output.is_dir(), "Start the registered H1 output first")
        with pypots_run_cache(args.output):
            args.function(args)


if __name__ == "__main__":
    main()
