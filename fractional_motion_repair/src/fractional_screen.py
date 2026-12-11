from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from fractional_models import (
    INITIAL_TEMPERING_DECAY,
    MemoryTemporalConvNet,
    fractional_trajectory_loss,
)
from pilot import (
    DurationAwareExpertRouter,
    GapAdaptiveResidualCompletion,
    PilotConfig,
    TemporalConvNet,
    completion_loss,
    evaluate_method,
    make_mask,
    parameter_count,
    seed_everything,
)
from raw_suite import make_train_val_loaders
from revision_splits import (
    SPLIT_MANIFEST,
    add_fold_arguments,
    require_legacy_runs,
    save_training_manifests,
    training_split,
)


SCREEN_CONDITIONS = (
    "temporal32",
    "temporal48",
    "limb48",
    "limb72",
    "mixed",
)
PRIMARY_CONDITIONS = ("limb48", "limb72", "mixed")
LONG_GAP_TRAIN_CONDITIONS = (
    "temporal32",
    "temporal48",
    "limb48",
    "limb72",
    "mixed",
)
VARIANTS = (
    "continued",
    "fractional_loss",
    "integer_memory",
    "fractional_memory",
    "fractional_memory_loss",
    "fractional_fixed",
    "fractional_fixed_loss",
)
KERNEL_VARIANTS = {
    "K0": {"mode": "instant"},
    "K1": {"mode": "integer"},
    "K2": {"mode": "integer", "finite_windows": (51, 65, 97)},
    "K3": {"mode": "fractional", "learn_orders": False},
    "K4": {"mode": "exponential"},
    "K5": {"mode": "tempered"},
    "K6": {"mode": "free"},
    "K7": {"mode": "tempered", "order_ranges": ((0.35, 0.65),)},
}
REVISION_KERNEL_VARIANTS = {
    **KERNEL_VARIANTS,
    **{
        f"B3_{name}": {**options, "output_projection": True}
        for name, options in KERNEL_VARIANTS.items()
    },
}


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_long_gap_train_mask(
    batch: int,
    frames: int,
    joints: int,
    generator: torch.Generator,
) -> torch.Tensor:
    masks = []
    for _ in range(batch):
        condition_index = int(
            torch.randint(
                len(LONG_GAP_TRAIN_CONDITIONS),
                (1,),
                generator=generator,
            )
        )
        masks.append(
            make_mask(
                1,
                frames,
                joints,
                LONG_GAP_TRAIN_CONDITIONS[condition_index],
                generator,
            )[0]
        )
    return torch.stack(masks)


def load_checkpoint(module: nn.Module, path: Path) -> dict[str, list[str]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["model"]
    if "backbone.memory.projection.weight" in state:
        options = REVISION_KERNEL_VARIANTS.get(payload.get("variant"), {})
        saved_projection = options.get("output_projection", False)
        backbone = getattr(module, "backbone", module)
        if saved_projection != getattr(backbone, "output_projection", False):
            raise RuntimeError(f"Output endpoint projection differs from checkpoint {path}")
    result = module.load_state_dict(state, strict=False)
    unexpected = list(result.unexpected_keys)
    missing = list(result.missing_keys)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")
    allowed_prefixes = ("backbone.memory.",)
    disallowed = [
        key for key in missing if not key.startswith(allowed_prefixes)
    ]
    if disallowed:
        raise RuntimeError(f"Checkpoint mismatch outside memory adapter: {disallowed}")
    return {"missing": missing, "unexpected": unexpected}


def build_short_expert(checkpoint: Path, device: torch.device, *, joints: int = 17) -> nn.Module:
    model = TemporalConvNet(
        frames=128,
        joints=joints,
        width=248,
        dilations=(1, 2, 4, 8, 16, 32),
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def build_long_expert(variant: str, *, joints: int = 17) -> tuple[nn.Module, float]:
    if variant in {"continued", "fractional_loss"}:
        backbone: nn.Module = TemporalConvNet(
            frames=128,
            joints=joints,
            width=248,
            dilations=(1, 2, 4, 8, 16, 32),
        )
    elif variant == "integer_memory":
        backbone = MemoryTemporalConvNet(frames=128, joints=joints, mode="integer")
    elif variant in {"fractional_memory", "fractional_memory_loss"}:
        backbone = MemoryTemporalConvNet(frames=128, joints=joints, mode="fractional")
    elif variant in {"fractional_fixed", "fractional_fixed_loss"}:
        backbone = MemoryTemporalConvNet(
            frames=128,
            joints=joints,
            mode="fractional",
            learn_orders=False,
        )
    elif variant in REVISION_KERNEL_VARIANTS:
        backbone = MemoryTemporalConvNet(frames=128, joints=joints, **REVISION_KERNEL_VARIANTS[variant])
    else:
        raise ValueError(f"Unknown variant: {variant}")
    model = GapAdaptiveResidualCompletion(
        backbone,
        zero_through=1,
        full_from=8,
    )
    fractional_weight = 0.1 if "loss" in variant else 0.0
    return model, fractional_weight


def fractional_orders(model: nn.Module) -> list[float] | None:
    backbone = getattr(model, "backbone", None)
    memory = getattr(backbone, "memory", None)
    if memory is None or memory.mode not in {"fractional", "tempered"}:
        return None
    values = memory.fractional_orders().detach().cpu().mean(dim=0)
    return [float(value) for value in values]


def tempering_decays(model: nn.Module) -> list[float] | None:
    memory = getattr(getattr(model, "backbone", None), "memory", None)
    if memory is None or memory.mode != "tempered":
        return None
    return memory.raw_decay.detach().square().cpu().tolist()


def nonfinite_tensor_names(tensors) -> list[str]:
    tensors = [(name, tensor) for name, tensor in tensors if tensor is not None]
    if not tensors:
        return []
    finite = torch.stack([torch.isfinite(tensor).all() for _, tensor in tensors]).tolist()
    return [name for (name, _), valid in zip(tensors, finite) if not valid]


@torch.no_grad()
def evaluate_router(
    router: nn.Module,
    val_loader: DataLoader,
    config: PilotConfig,
    baseline: dict[str, float] | None = None,
) -> tuple[dict[str, dict[str, float]], float]:
    metrics: dict[str, dict[str, float]] = {}
    for condition_index, condition in enumerate(SCREEN_CONDITIONS):
        metrics[condition] = evaluate_method(
            router,
            val_loader,
            condition,
            config.seed + 50_000 + condition_index,
            next(router.parameters()).device,
            warmup=False,
        )
    if baseline is None:
        score = float(np.mean([metrics[item]["mpjpe"] for item in PRIMARY_CONDITIONS]))
    else:
        score = float(
            np.mean(
                [
                    metrics[item]["mpjpe"] / baseline[item]
                    for item in PRIMARY_CONDITIONS
                ]
            )
        )
    return metrics, score


def train_extension(
    name: str,
    long_expert: nn.Module,
    short_expert: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: PilotConfig,
    device: torch.device,
    out_dir: Path,
    baseline: dict[str, float],
    fractional_weight: float,
    memory_lr_multiplier: float,
) -> tuple[nn.Module, list[dict[str, object]]]:
    memory_parameters = []
    backbone_parameters = []
    for parameter_name, parameter in long_expert.named_parameters():
        destination = (
            memory_parameters
            if ".memory." in parameter_name
            else backbone_parameters
        )
        destination.append(parameter)
    parameter_groups = [
        {
            "params": backbone_parameters,
            "lr": config.learning_rate,
            "weight_decay": config.weight_decay,
        }
    ]
    if memory_parameters:
        parameter_groups.append(
            {
                "params": memory_parameters,
                "lr": config.learning_rate * memory_lr_multiplier,
                "weight_decay": config.weight_decay,
            }
        )
    optimizer = torch.optim.AdamW(parameter_groups)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    generator = torch.Generator().manual_seed(config.seed + 17)
    router = DurationAwareExpertRouter(short_expert, long_expert)
    best_score = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, object]] = []
    stale_epochs = 0
    stability: dict[str, object] = {
        "variant": name,
        "seed": config.seed,
        "status": "training",
        "first_nonfinite": None,
        "finite_optimizer_steps": 0,
        "best_epoch": None,
        "minimum_amp_scale": scaler.get_scale(),
        "masked_context_precision": "float32_or_float64",
    }

    def save_status() -> None:
        (out_dir / f"{name}_history.json").write_text(
            json.dumps(history, indent=2, allow_nan=False), encoding="utf-8"
        )
        (out_dir / f"{name}_stability.json").write_text(
            json.dumps(stability, indent=2, allow_nan=False), encoding="utf-8"
        )

    def fail_nonfinite(stage: str, names: list[str]) -> None:
        details = {
            "epoch": epoch,
            "batch": batch_index,
            "stage": stage,
            "tensors": names,
            "amp_scale": scaler.get_scale(),
        }
        stability.update(status="failed", first_nonfinite=details)
        save_status()
        raise FloatingPointError(f"{name} non-finite training state: {json.dumps(details)}")

    for epoch in range(1, config.epochs + 1):
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)
        long_expert.train()
        short_expert.eval()
        total_loss = 0.0
        total_fractional = 0.0
        samples = 0
        batch_index = 0
        started = time.perf_counter()
        for batch_index, target in enumerate(train_loader, start=1):
            target = target.to(device, non_blocking=True)
            mask = make_long_gap_train_mask(
                len(target),
                target.shape[1],
                target.shape[2],
                generator,
            ).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                prediction = long_expert(target, mask)
                base_loss, _ = completion_loss(prediction, target, mask, config)
                if fractional_weight > 0.0:
                    fractional = fractional_trajectory_loss(
                        prediction,
                        target,
                        mask,
                        alpha=0.5,
                        kernel_size=5,
                    )
                else:
                    fractional = prediction.new_zeros(())
                loss = base_loss + fractional_weight * fractional
            if not torch.isfinite(loss):
                fail_nonfinite("loss", ["loss"])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            bad_gradients = nonfinite_tensor_names(
                (key, parameter.grad) for key, parameter in long_expert.named_parameters()
            )
            if bad_gradients:
                fail_nonfinite("unscaled_gradient", bad_gradients)
            gradient_norm = torch.nn.utils.clip_grad_norm_(long_expert.parameters(), 1.0)
            if not torch.isfinite(gradient_norm):
                fail_nonfinite("gradient_norm", ["total_gradient_norm"])
            scaler.step(optimizer)
            scaler.update()
            bad_parameters = nonfinite_tensor_names(long_expert.named_parameters())
            if bad_parameters:
                fail_nonfinite("parameter_after_step", bad_parameters)
            stability["finite_optimizer_steps"] += 1
            stability["minimum_amp_scale"] = min(stability["minimum_amp_scale"], scaler.get_scale())
            total_loss += float(loss.detach()) * len(target)
            total_fractional += float(fractional.detach()) * len(target)
            samples += len(target)

        metrics, score = evaluate_router(router, val_loader, config, baseline)
        if not math.isfinite(score):
            fail_nonfinite("validation", ["val_relative_primary"])
        bad_metrics = [
            condition for condition in SCREEN_CONDITIONS
            if not math.isfinite(metrics[condition]["mpjpe"])
        ]
        if bad_metrics:
            fail_nonfinite("validation", bad_metrics)
        record: dict[str, object] = {
            "epoch": epoch,
            "train_loss": total_loss / max(samples, 1),
            "fractional_loss": total_fractional / max(samples, 1),
            "val_relative_primary": score,
            "seconds": time.perf_counter() - started,
            "fractional_orders": fractional_orders(long_expert),
            "tempering_decays": tempering_decays(long_expert),
            "memory_lr_multiplier": memory_lr_multiplier,
        }
        for condition in SCREEN_CONDITIONS:
            record[f"val_{condition}_mpjpe"] = metrics[condition]["mpjpe"]
        history.append(record)
        print(json.dumps({"variant": name, **record}), flush=True)

        if score < best_score - 1e-5:
            best_score = score
            stability["best_epoch"] = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in long_expert.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        save_status()
        if stale_epochs >= 4:
            print(f"[{name}] early stopping at epoch {epoch}", flush=True)
            break

    if best_state is None:
        raise RuntimeError(f"No checkpoint produced for {name}")
    long_expert.load_state_dict(best_state)
    torch.save(
        {
            "model": best_state,
            "config": asdict(config),
            "variant": name,
            "fractional_weight": fractional_weight,
        },
        out_dir / f"{name}_best.pt",
    )
    stability.update(status="completed", best_val_relative_primary=best_score)
    save_status()
    return long_expert, history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-cache-dir",
        type=Path,
        default=Path("data/raw60"),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--split-seed", type=int)
    add_fold_arguments(parser)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-windows", type=int, default=2)
    parser.add_argument("--val-windows", type=int, default=3)
    parser.add_argument("--memory-lr-multiplier", type=float, default=10.0)
    parser.add_argument("--variants")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    default_seed = 20260829 if args.fold is None else 20261201
    default_variants = ",".join(VARIANTS) if args.fold is None else "continued"
    variants_arg = default_variants if args.variants is None else args.variants
    variants = tuple(item.strip() for item in variants_arg.split(",") if item.strip())
    unknown = sorted(set(variants) - {*VARIANTS, *REVISION_KERNEL_VARIANTS})
    if unknown:
        raise ValueError(f"Unknown variants: {unknown}")
    config = PilotConfig(
        seed=default_seed if args.seed is None else args.seed,
        epochs=min(args.epochs, 3) if args.quick else args.epochs,
        batch_size=min(args.batch_size, 8) if args.quick else args.batch_size,
        learning_rate=1e-4,
    )
    seed_everything(config.seed)
    with np.load(args.raw_cache_dir / "metadata.npz") as metadata:
        names = np.asarray(metadata["names"]).astype(str)
    splits, split_seed, split_manifest = training_split(names, args, legacy_seed=20260829)
    if split_manifest is None:
        require_legacy_runs([args.base_run])
    else:
        base_split_path = args.base_run / SPLIT_MANIFEST
        if (
            not base_split_path.is_file()
            or json.loads(base_split_path.read_text(encoding="utf-8")) != split_manifest
        ):
            raise ValueError("Base experts must use the same fold and sequence lists")
        base_manifest_path = args.base_run / "raw_suite_manifest.json"
        base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
        if (
            base_manifest["config"]["seed"] != config.seed
            or base_manifest.get("test_set_accessed") is not False
        ):
            raise ValueError("Base experts must use the same seed with the test set held out")
    if args.quick:
        splits = {
            "train": splits["train"][:128],
            "val": splits["val"][:48],
            "test": np.asarray([], dtype=np.int64),
        }
    manifest = {
        "stage": "development_validation_only",
        "test_set_accessed": False,
        "config": asdict(config),
        "split_seed": split_seed,
        "split_counts": {key: int(len(value)) for key, value in splits.items()},
        "screen_conditions": SCREEN_CONDITIONS,
        "primary_conditions": PRIMARY_CONDITIONS,
        "training_mask_curriculum": LONG_GAP_TRAIN_CONDITIONS,
        "variants": variants,
        "memory_lr_multiplier": args.memory_lr_multiplier,
        "initialization": str(args.base_run / "gap_router_best.pt"),
        "fractional_loss_reference": {
            "alpha": 0.5,
            "kernel_size": 5,
            "weight": 0.1,
        },
        "memory_adapter": {
            "signal": "endpoint_constrained_visible_increment_bridge",
            "order_sharing": "joint_specific_xyz_shared",
            "kernel_size": 97,
            "fractional_order_ranges": [
                [0.10, 0.35],
                [0.35, 0.65],
                [0.65, 0.90],
            ],
            "finite_window_control": [9, 33, 97],
        },
    }
    if split_manifest is not None:
        manifest.update(stage="revision_validation_only", fold=args.fold, split_manifest=SPLIT_MANIFEST)
    kernel_variants = {
        name: REVISION_KERNEL_VARIANTS[name] for name in variants if name in REVISION_KERNEL_VARIANTS
    }
    if kernel_variants:
        manifest["kernel_variants"] = kernel_variants
        manifest["initial_tempering_decay"] = INITIAL_TEMPERING_DECAY
    save_training_manifests(args.out_dir / "screen_manifest.json", manifest, split_manifest)
    print(json.dumps(manifest, indent=2), flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    short_expert = build_short_expert(
        args.base_run / "matched_tcn_best.pt", device
    )
    original_long, _ = build_long_expert("continued")
    load_checkpoint(original_long, args.base_run / "gap_router_best.pt")
    original_long.to(device).eval()
    baseline_router = DurationAwareExpertRouter(short_expert, original_long)
    num_workers = 0 if split_manifest is not None else 2
    _, baseline_val_loader = make_train_val_loaders(
        args.raw_cache_dir,
        splits,
        config,
        args.train_windows,
        args.val_windows,
        args.quick,
        num_workers=num_workers,
    )
    baseline_metrics, _ = evaluate_router(
        baseline_router,
        baseline_val_loader,
        config,
    )
    baseline_mpjpe = {
        condition: baseline_metrics[condition]["mpjpe"]
        for condition in SCREEN_CONDITIONS
    }

    trained: dict[str, nn.Module] = {}
    initialization: dict[str, dict[str, list[str]]] = {}
    for variant in variants:
        seed_everything(config.seed)
        train_loader, val_loader = make_train_val_loaders(
            args.raw_cache_dir,
            splits,
            config,
            args.train_windows,
            args.val_windows,
            args.quick,
            num_workers=num_workers,
        )
        long_expert, fractional_weight = build_long_expert(variant)
        initialization[variant] = load_checkpoint(
            long_expert, args.base_run / "gap_router_best.pt"
        )
        long_expert.to(device)
        print(
            f"training={variant} parameters={parameter_count(long_expert)} "
            f"fractional_weight={fractional_weight}",
            flush=True,
        )
        trained[variant], _ = train_extension(
            variant,
            long_expert,
            short_expert,
            train_loader,
            val_loader,
            config,
            device,
            args.out_dir,
            baseline_mpjpe,
            fractional_weight,
            args.memory_lr_multiplier,
        )

    rows: list[dict[str, object]] = []
    for method_name, long_expert in (
        ("dancerouter", original_long),
        *trained.items(),
    ):
        _, val_loader = make_train_val_loaders(
            args.raw_cache_dir,
            splits,
            config,
            args.train_windows,
            args.val_windows,
            args.quick,
            num_workers=num_workers,
        )
        router = DurationAwareExpertRouter(short_expert, long_expert)
        metrics, score = evaluate_router(
            router,
            val_loader,
            config,
            baseline_mpjpe if method_name != "dancerouter" else None,
        )
        for condition in SCREEN_CONDITIONS:
            rows.append(
                {
                    "seed": config.seed,
                    "method": method_name,
                    "condition": condition,
                    "mpjpe": metrics[condition]["mpjpe"],
                    "velocity_error": metrics[condition]["velocity_error"],
                    "bone_relative_error": metrics[condition]["bone_relative_error"],
                    "relative_to_dancerouter": (
                        metrics[condition]["mpjpe"] / baseline_mpjpe[condition]
                    ),
                    "relative_primary_score": score,
                    "parameters_long_expert": parameter_count(long_expert),
                    "fractional_orders": fractional_orders(long_expert),
                }
            )

    score_by_method = {
        method: float(
            np.mean(
                [
                    row["relative_to_dancerouter"]
                    for row in rows
                    if row["method"] == method
                    and row["condition"] in PRIMARY_CONDITIONS
                ]
            )
        )
        for method in ["dancerouter", *variants]
    }
    fractional_candidates = [
        name
        for name in (
            "fractional_memory",
            "fractional_memory_loss",
            "fractional_fixed",
            "fractional_fixed_loss",
        )
        if name in score_by_method
    ]
    best_fractional = min(
        fractional_candidates,
        key=score_by_method.__getitem__,
        default=None,
    )
    controls = [
        name
        for name in ("continued", "fractional_loss", "integer_memory")
        if name in score_by_method
    ]
    best_control_score = min(
        (score_by_method[name] for name in controls),
        default=math.inf,
    )
    regressions = []
    if best_fractional is not None:
        regressions = [
            row["condition"]
            for row in rows
            if row["method"] == best_fractional
            and row["relative_to_dancerouter"] > 1.015
        ]
    gate = {
        "best_fractional_variant": best_fractional,
        "relative_primary_scores": score_by_method,
        "best_fractional_beats_original_by_0_5_percent": (
            best_fractional is not None
            and score_by_method[best_fractional] <= 0.995
        ),
        "best_fractional_beats_controls_by_0_2_percent": (
            best_fractional is not None
            and score_by_method[best_fractional] <= best_control_score - 0.002
        ),
        "conditions_with_more_than_1_5_percent_regression": regressions,
        "advance_to_test": (
            best_fractional is not None
            and score_by_method[best_fractional] <= 0.995
            and score_by_method[best_fractional] <= best_control_score - 0.002
            and not regressions
        ),
    }
    write_csv(args.out_dir / "screen_results.csv", rows)
    (args.out_dir / "screen_results.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    (args.out_dir / "screen_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    (args.out_dir / "initialization_report.json").write_text(
        json.dumps(initialization, indent=2), encoding="utf-8"
    )
    print(json.dumps(gate, indent=2), flush=True)


if __name__ == "__main__":
    main()
