"""Data boundaries and frozen predictors for the boundary-correction study."""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from baseline_test import environment, verify_motions
from baseline_train import load_method, select_epoch
from bridge_ablation import TRAINING_SEEDS
from external_baselines import SaitsCompletion
from kernel_test import digest, evaluation_runtime, file_record, now, read_json, verify_file, write_json
from pilot import PilotConfig, completion_loss, make_mask, seed_everything
from raw_suite import make_train_val_loaders
from revision_splits import revision_split
from run_suite import build_model

D1B_SHA = "f7b002cf8b8252c711898c759eeefa3218b051fb027e415354373150a4f8e994"
LAFAN_HASHES = {
    "metadata.npz": "9d99dc5811053c1c148e3fde541ddbe716c66c4092a454984767c5e48dc53846",
    "motions_f32.npy": "89ec704dd40b0ed835e649c20a30012c11b5b71c3461bda857a6fa39bf651015",
}
AIST_MODELS = ("saits", "patch_transformer", "bigru", "transformer")
TRANSFER_MODELS = AIST_MODELS[:2]
ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/revision/analysis_plans/BoundaryCorrection.md"


def require(test, message):
    if not test:
        raise ValueError(message)


def setup_device():
    torch.set_num_threads(2)
    seed_everything(TRAINING_SEEDS[0])
    device = torch.device("cuda")
    runtime = evaluation_runtime(device)
    require(runtime == {
        "device_type": "cuda", "device_name": "NVIDIA RTX A6000",
        "pytorch": "2.6.0+cu124", "cuda": "12.4", "cudnn": 90100, "default_dtype": "torch.float32",
        "autocast_enabled": False, "matmul_allow_tf32": False, "cudnn_allow_tf32": True,
        "cudnn_deterministic": True, "cudnn_benchmark": False, "cpu_threads": 2,
    }, f"Unexpected runtime: {runtime}")
    return device


def aist_inputs(freeze_path: Path, fold: int):
    require(digest(freeze_path) == D1B_SHA, "D1b freeze changed")
    freeze = read_json(freeze_path)
    require(freeze["models_frozen"] and freeze["dependencies"] == environment(), "D1b environment changed")
    verify_motions(freeze)
    cache = Path(freeze["raw_cache_dir"])
    meta = verify_file(freeze["metadata"])
    require(meta.resolve() == (cache / "metadata.npz").resolve(), "Unexpected metadata location")
    with np.load(meta, allow_pickle=False) as data:
        split, manifest = revision_split(data["names"], fold, verify_file(freeze["ignore_list"]))
    roster = ROOT / f"fractional_motion_repair/results/revision/splits/primary/fold{fold}.json"
    require(read_json(roster) == manifest, "Published roster differs")
    runs = {r["seed"]: r for r in freeze["runs"] if r["fold"] == fold}
    require(set(runs) == set(TRAINING_SEEDS), "Missing trained seeds")
    for row in runs.values():
        require(row["split"] == manifest and row["eligible_test_indices"] == split["test"].tolist(),
                "D1b release and evaluation rosters differ")
        for model in AIST_MODELS:
            verify_file(row["methods"][model]["checkpoint"])
    return cache, split, runs


def lafan_inputs(cache: Path, subject: int):
    """Reject other archives, including a cache containing subject 5."""
    require(subject in (1, 2, 3, 4), "Only development subjects are eligible")
    for name, sha in LAFAN_HASHES.items():
        require(digest(cache / name) == sha, f"Unexpected development file {name}")
    with np.load(cache / "metadata.npz", allow_pickle=False) as data:
        people = data["subjects"]
        require(set(people) == {1, 2, 3, 4} and len(people) == 64 and data["lengths"].sum() == 406819,
                "Unexpected development roster")
    calibration = subject % 4 + 1
    return {"train": np.flatnonzero((people != subject) & (people != calibration)),
            "val": np.flatnonzero(people == calibration), "test": np.flatnonzero(people == subject)}


def config_for(seed: int):
    return PilotConfig(seed=seed, batch_size=16, epochs=300, learning_rate=3e-4)


def lafan_model(method, seed):
    if method == "saits":
        return SaitsCompletion(frames=128, features=66)
    require(method == "patch_transformer", "Unspecified transfer backbone")
    return build_model(method, config_for(seed), joints=22)[0]


@torch.inference_mode()
def selection_score(net, loader, seed, device):
    """Select on the fixed mixed masks, counting non-root missing points only."""
    net.eval()
    generator = torch.Generator().manual_seed(seed + 1000)
    total, points = 0., 0
    for target in loader:
        target = target.to(device)
        mask = make_mask(len(target), 128, 22, "mixed", generator).to(device)
        prediction = net(torch.where(mask.bool(), target, 0.), mask)
        missing = ~mask[:, :, 1:, 0].bool()
        errors = (prediction[:, :, 1:] - target[:, :, 1:]).norm(dim=-1)
        total += errors[missing].sum().item()
        points += missing.sum().item()
    return total / points


def train_lafan(cache, subject, method, seed, directory, device):
    """Fit a base predictor on two development subjects, selected on a third."""
    split = lafan_inputs(cache, subject)
    config = config_for(seed)
    seed_everything(seed)
    train, val = make_train_val_loaders(cache, split, config, 32, 12, False, num_workers=0)
    net = lafan_model(method, seed).to(device)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "intent.json", {
        "started": now(), "role": "development", "subject5_accessed": False,
        "held_out_development_subject": subject, "calibration_subject": subject % 4 + 1,
        "model": method, "config": asdict(config), "runtime": evaluation_runtime(device),
        "train_windows": len(train.dataset), "select_windows": len(val.dataset),
        "parameters": sum(p.numel() for p in net.parameters() if p.requires_grad),
    }, exclusive=True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda")
    generator = torch.Generator().manual_seed(seed + 17)
    best, stale, history, skipped = math.inf, 0, [], []
    for epoch in range(1, config.epochs + 1):
        train.dataset.set_epoch(epoch)
        net.train()
        total, count, updates = 0., 0, 0
        for batch_id, target in enumerate(train, start=1):
            target = target.to(device, non_blocking=True)
            mask = make_mask(len(target), 128, 22, "train", generator).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                if method == "saits":
                    loss = net.training_loss(target, mask)
                else:
                    loss, _ = completion_loss(net(target, mask), target, mask, config)
            require(torch.isfinite(loss).item(), "Nonfinite training objective")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            prior = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < prior:
                skipped.append([epoch, batch_id, prior, scaler.get_scale()])
            else:
                require(torch.isfinite(norm).item(), "Gradient overflow without an AMP skip")
                updates += 1
            total += loss.item() * len(target)
            count += len(target)
        require(updates > 0, "No parameter updates in epoch")
        score = selection_score(net, val, seed, device)
        require(math.isfinite(score), "Nonfinite selection score")
        history.append({"epoch": epoch, "train_loss": total / count, "val_mpjpe": score, "updates": updates})
        write_json(directory / "history.json", {"epochs": history, "amp_skips": skipped})
        if score < best - 1e-6:
            best, stale = score, 0
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
        if stale == 10:
            break
    selected = select_epoch(history)
    require(best == selected["val_mpjpe"] and all(torch.isfinite(p).all() for p in state.values()),
            "Invalid selected checkpoint")
    path = directory / "best.pt"
    torch.save({"model": state, "method": method, "seed": seed, "subject": subject}, path)
    write_json(directory / "receipt.json", {
        "intent": file_record(directory / "intent.json"), "checkpoint": file_record(path),
        "history": file_record(directory / "history.json"), "epochs": len(history),
        "selected_epoch": selected["epoch"], "amp_skips": len(skipped), "completed": now(),
    }, exclusive=True)


def frozen_predictor(method, seed, fold, device, directory, aist_runs=None):
    if aist_runs is not None:
        record = aist_runs[seed]["methods"][method]
        net = load_method(method, config_for(seed), verify_file(record["checkpoint"]), device)
    else:
        record = read_json(directory / "receipt.json")
        intent = read_json(verify_file(record["intent"]))
        require((intent["model"], intent["config"]["seed"], intent["held_out_development_subject"],
                 intent["subject5_accessed"]) == (method, seed, fold, False), "Training identity changed")
        history = read_json(verify_file(record["history"]))["epochs"]
        require(select_epoch(history)["epoch"] == record["selected_epoch"], "Selection mismatch")
        payload = torch.load(verify_file(record["checkpoint"]), map_location="cpu", weights_only=True)
        require((payload["method"], payload["seed"], payload["subject"]) == (method, seed, fold),
                "Checkpoint belongs to another transfer split")
        net = lafan_model(method, seed)
        net.load_state_dict(payload["model"], strict=True)
        net = net.to(device).eval()
    return net, record["checkpoint"]["sha256"], record["selected_epoch"]
