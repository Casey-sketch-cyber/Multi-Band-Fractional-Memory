from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from fractional_screen import build_long_expert, build_short_expert, load_checkpoint
from kernel_test import METHODS, STAGE, read_json, verify_file
from pilot import DurationAwareExpertRouter, make_mask


FUSED_MODES = {"exponential", "fractional", "free", "tempered"}


def count_parameters(model: torch.nn.Module, trainable_only: bool) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )


def synthetic_batch(batch_size: int, device: torch.device, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed + batch_size)
    motion = torch.randn(batch_size, 128, 17, 3, generator=generator).to(device)
    mask = make_mask(batch_size, 128, 17, "limb72", generator).to(device)
    return motion, mask


@torch.no_grad()
def benchmark(
    model: Callable,
    batch_size: int,
    warmup: int,
    repetitions: int,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    motion, mask = synthetic_batch(batch_size, device, seed)
    if isinstance(model, torch.nn.Module):
        model.eval()
    for _ in range(warmup):
        model(motion, mask)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    timings = []
    for _ in range(repetitions):
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        model(motion, mask)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings.append(1000.0 * (time.perf_counter() - started))

    timing = np.asarray(timings, dtype=np.float64)
    quartiles = np.percentile(timing, (25, 75))
    peak_memory = (
        float(torch.cuda.max_memory_allocated()) / (1024.0**2)
        if device.type == "cuda"
        else 0.0
    )
    return {
        "median_ms_per_batch": float(np.median(timing)),
        "p95_ms_per_batch": float(np.percentile(timing, 95)),
        "median_ms_per_window": float(np.median(timing) / batch_size),
        "iqr_ms_per_window": float((quartiles[1] - quartiles[0]) / batch_size),
        "p95_ms_per_window": float(np.percentile(timing, 95) / batch_size),
        "peak_allocated_mib": peak_memory,
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark_revision(args: argparse.Namespace, device: torch.device) -> None:
    # The timing inputs are synthetic. Only checkpoint records are read from
    # the freeze so the optimization can be compared on the exact same weights.
    frozen = read_json(args.revision_freeze)
    if frozen.get("stage") != STAGE or frozen.get("models_frozen") is not True:
        raise ValueError("Expected the milestone C checkpoint freeze")
    runs = [
        run for run in frozen["runs"]
        if (run["fold"], run["seed"]) == (args.fold, args.training_seed)
    ]
    if len(runs) != 1 or set(runs[0]["methods"]) != set(METHODS):
        raise ValueError("The selected fold and training seed need all nine methods")
    run = runs[0]
    short = build_short_expert(verify_file(run["short_checkpoint"]), device)
    hardware = {
        "device": device.type,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "pytorch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cpu_threads": torch.get_num_threads(),
        "dtype": "float32",
        "input": "synthetic_limb72",
    }
    rows: list[dict[str, object]] = []
    for method, variant in METHODS.items():
        record = run["methods"][method]
        if record["variant"] != variant:
            raise ValueError(f"Checkpoint variant differs from {method}")
        long_expert, _ = build_long_expert(variant)
        checkpoint = verify_file(record["checkpoint"])
        if load_checkpoint(long_expert, checkpoint)["missing"]:
            raise ValueError(f"Incomplete selected checkpoint for {method}")
        model = DurationAwareExpertRouter(short, long_expert).to(device).eval()
        memory = getattr(long_expert.backbone, "memory", None)
        fused = memory is not None and memory.mode in FUSED_MODES
        for batch_size in (1, 32):
            maximum_error = 0.0
            if fused:
                motion, mask = synthetic_batch(batch_size, device, args.seed)
                with torch.no_grad():
                    reference = model(motion, mask)
                    with patch.object(memory, "use_fused_inference", True):
                        optimized = model(motion, mask)
                    torch.testing.assert_close(optimized, reference, rtol=2e-5, atol=2e-6)
                    maximum_error = float((optimized - reference).abs().max())
                del motion, mask, reference, optimized
                memory._inference_kernel_cache = None

            cases = ("reference", "optimized") if fused else ("reference",)
            for implementation in cases:
                context = (
                    patch.object(memory, "use_fused_inference", True)
                    if implementation == "optimized" else nullcontext()
                )
                with context:
                    measurements = benchmark(
                        model, batch_size, args.warmup, args.repetitions, device, args.seed,
                    )
                row = {
                    "method": method, "implementation": implementation,
                    "fold": args.fold, "training_seed": args.training_seed,
                    "checkpoint_sha256": record["checkpoint"]["sha256"],
                    "batch_size": batch_size,
                    "total_parameters": count_parameters(model, trainable_only=False),
                    "trainable_parameters": count_parameters(model, trainable_only=True),
                    "warmup": args.warmup, "repetitions": args.repetitions,
                    "max_abs_output_difference": maximum_error,
                    **hardware, **measurements,
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
        del model, memory, long_expert
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_csv(args.out_dir / "efficiency.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-run", type=Path)
    parser.add_argument("--fractional-run", type=Path)
    parser.add_argument("--revision-freeze", type=Path, help="Benchmark the frozen B0 and K0–K7 checkpoints")
    parser.add_argument("--d2", action="store_true", help="Run the registered T3.8 benchmark in both cuDNN modes")
    parser.add_argument("--baseline-source", type=Path)
    parser.add_argument("--baseline-runs", type=Path)
    parser.add_argument("--baseline-selection", type=Path)
    parser.add_argument("--deployment-parity", type=Path, help="Passing D2 deployment-consistency receipt")
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument("--training-seed", type=int, default=20261201)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repetitions", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260829)
    args = parser.parse_args()
    if args.warmup is None:
        args.warmup = 50 if args.d2 else 100
    if args.d2:
        if not (args.revision_freeze and args.baseline_source and args.baseline_runs and args.baseline_selection
                and args.deployment_parity):
            parser.error("--d2 requires --revision-freeze, --baseline-source, --baseline-runs, "
                         "--baseline-selection and --deployment-parity")
        if args.base_run or args.fractional_run:
            parser.error("--d2 cannot be combined with legacy run arguments")
        if (args.fold, args.training_seed, args.warmup, args.repetitions) != (0, 20261201, 50, 500):
            parser.error("D2 timing uses fold 0, seed 20261201, 50 warmups and 500 repetitions")
        from benchmark_d2 import benchmark_d2

        benchmark_d2(args, torch.device(args.device or "cuda"), benchmark, count_parameters, write_csv)
        return
    if args.baseline_source or args.baseline_runs or args.baseline_selection or args.deployment_parity:
        parser.error("Baseline and deployment-parity arguments require --d2")
    if args.revision_freeze:
        if args.base_run or args.fractional_run:
            parser.error("--revision-freeze cannot be combined with legacy run arguments")
    elif not (args.base_run and args.fractional_run):
        parser.error("provide --revision-freeze or both --base-run and --fractional-run")
    if args.warmup < 0 or args.repetitions < 1 or (args.revision_freeze and args.warmup < 1):
        parser.error("repetitions must be positive and revision benchmarks need a positive warmup")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.revision_freeze:
        benchmark_revision(args, device)
        return
    rows: list[dict[str, object]] = []
    for method_name, variant, checkpoint in (
        ("dancerouter", "continued", args.base_run / "gap_router_best.pt"),
        (
            "finite_bridge",
            "integer_memory",
            args.fractional_run / "integer_memory_best.pt",
        ),
        (
            "fractional_bridge",
            "fractional_memory_loss",
            args.fractional_run / "fractional_memory_loss_best.pt",
        ),
    ):
        short_expert = build_short_expert(
            args.base_run / "matched_tcn_best.pt",
            device,
        )
        long_expert, _ = build_long_expert(variant)
        load_checkpoint(long_expert, checkpoint)
        model = DurationAwareExpertRouter(short_expert, long_expert.to(device)).to(device)
        for batch_size in (1, 32):
            row = {
                "method": method_name,
                "batch_size": batch_size,
                "total_parameters": count_parameters(model, trainable_only=False),
                "trainable_parameters": count_parameters(model, trainable_only=True),
                "warmup": args.warmup,
                "repetitions": args.repetitions,
                **benchmark(
                    model,
                    batch_size,
                    args.warmup,
                    args.repetitions,
                    device,
                    args.seed,
                ),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
        del model, long_expert, short_expert
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_csv(args.out_dir / "fractional_latency.csv", rows)
    (args.out_dir / "fractional_latency.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
