"""Profile a warmed CT batch on the same synthetic inputs as the D2 benchmark."""

from __future__ import annotations

import argparse
import platform
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from benchmark_d2 import CUDNN_MODES, cudnn_settings, gpu_identity, gpu_idle_snapshot
from benchmark_fractional_latency import synthetic_batch
from kernel_test import digest, evaluation_runtime, read_json, source_hashes, write_json
from verify_kernel_inner_parity import TRAINING_SEED, configure_runtime, load_router, revision_checkpoint_run


BATCH_SIZE = 32
TOP_COUNT = 20
FORWARD_MARKER = "CT.forward"
CONV_MARKER_PREFIX = "CT.Conv1d."


def require_cuda(model, motion, mask, device: torch.device) -> None:
    locations = {"motion": motion.device, "mask": mask.device}
    locations.update((name, tensor.device) for name, tensor in model.named_parameters())
    locations.update((name, tensor.device) for name, tensor in model.named_buffers())
    misplaced = {name: str(actual) for name, actual in locations.items() if actual != device}
    if misplaced:
        raise RuntimeError(f"CT parameters, buffers and inputs must be on {device}: {misplaced}")


def label_forward(forward, label: str):
    @wraps(forward)
    def forward_with_label(*args, **kwargs):
        with record_function(label):
            return forward(*args, **kwargs)

    return forward_with_label


@contextmanager
def annotate_convolutions(model):
    with ExitStack() as replacements:
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Conv1d):
                label = f"{CONV_MARKER_PREFIX}{name} taps={module.kernel_size[0]} dilation={module.dilation[0]}"
                replacements.enter_context(patch.object(module, "forward", label_forward(module.forward, label)))
        yield


def operator_row(event) -> dict:
    return {
        "operator": event.key,
        "device": "CUDA" if event.device_time_total > 0 else "CPU",
        "calls": event.count,
        "cpu_self_us": event.self_cpu_time_total,
        "cpu_total_us": event.cpu_time_total,
        "cuda_self_us": event.self_device_time_total,
        "cuda_total_us": event.device_time_total,
        "input_shapes": event.input_shapes,
    }


def summarize_profile(trace) -> dict:
    events = trace.key_averages(group_by_input_shape=True)
    operators = [operator_row(event) for event in events if event.key.startswith("aten::")]
    operators.sort(key=lambda row: max(row["cpu_self_us"], row["cuda_self_us"]), reverse=True)
    kernels = [
        operator_row(event) for event in events if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    kernels.sort(key=lambda row: row["cuda_total_us"], reverse=True)
    convolutions = [operator_row(event) for event in events if event.key.startswith(CONV_MARKER_PREFIX)]
    forward = next(event for event in events if event.key == FORWARD_MARKER)
    return {
        "forward": operator_row(forward),
        "top_20_operators": operators[:TOP_COUNT],
        "top_20_cuda_kernels": kernels[:TOP_COUNT],
        "convolution_layers": convolutions,
    }


def has_cuda_operator_timings(result: dict) -> bool:
    return (
        len(result["top_20_operators"]) == TOP_COUNT
        and any(row["cuda_total_us"] > 0 for row in result["top_20_operators"])
        and any(row["cuda_total_us"] > 0 for row in result["convolution_layers"])
    )


def capture_forward(model, motion, mask, device: torch.device, profiler) -> dict:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with annotate_convolutions(model):
        with profiler as trace:
            start.record()
            with record_function(FORWARD_MARKER):
                prediction = model(motion, mask)
            end.record()
            torch.cuda.synchronize(device)
    if prediction.device != device:
        raise RuntimeError(f"CT produced its profile output on {prediction.device}")
    return {"forward_cuda_event_ms": start.elapsed_time(end), **summarize_profile(trace)}


@torch.no_grad()
def profile_ct(model, motion, mask, device: torch.device, warmup: int) -> dict:
    require_cuda(model, motion, mask, device)
    for _ in range(warmup):
        model(motion, mask)
    torch.cuda.synchronize(device)
    primary = capture_forward(
        model, motion, mask, device,
        profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True),
    )
    if has_cuda_operator_timings(primary):
        backend = "kineto_cuda_kernels" if primary["top_20_cuda_kernels"] else "torch_profiler_cuda_events"
        return {"profiler_backend": backend, "profiled_forwards": 1, **primary}
    diagnostic = {
        "forward_cuda_event_ms": primary["forward_cuda_event_ms"],
        "forward_cuda_total_us": primary["forward"]["cuda_total_us"],
        "cuda_kernels_captured": len(primary["top_20_cuda_kernels"]),
        "ct_convolutions_with_cuda_time": sum(row["cuda_total_us"] > 0 for row in primary["convolution_layers"]),
    }
    print(f"CUDA activity trace lacked CT operator attribution: {diagnostic}. Retrying with CUDA events.", flush=True)
    fallback = capture_forward(
        model, motion, mask, device,
        torch.autograd.profiler.profile(use_device="cuda", use_kineto=False, record_shapes=True),
    )
    if not has_cuda_operator_timings(fallback):
        raise RuntimeError("Both profiler backends failed to record CT CUDA operator timings")
    return {
        "profiler_backend": "autograd_profiler_cuda_events",
        "profiled_forwards": 2,
        "activity_trace_diagnostic": diagnostic,
        **fallback,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision-freeze", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument(
        "--allow-other-gpu-work", action="store_true",
        help="Use the assigned GPU to diagnose CT while another GPU is occupied.",
    )
    args = parser.parse_args()
    if args.warmup < 1:
        parser.error("--warmup must be positive")

    device = torch.device("cuda:0")
    configure_runtime(device, TRAINING_SEED)
    nvidia, gpu = gpu_identity(device)
    frozen = read_json(args.revision_freeze)
    run = revision_checkpoint_run(frozen)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    model, _ = load_router(run, "B0", "continued", device)
    motion, mask = synthetic_batch(BATCH_SIZE, device, args.seed)
    profiles = {}
    for mode in CUDNN_MODES:
        with cudnn_settings(mode):
            before = gpu_idle_snapshot(
                nvidia, gpu["uuid"], f"CT profile ({mode})", "before", device,
                allow_other_gpu_work=args.allow_other_gpu_work,
            )
            summary = profile_ct(model, motion, mask, device, args.warmup)
            after = gpu_idle_snapshot(
                nvidia, gpu["uuid"], f"CT profile ({mode})", "after", device,
                allow_other_gpu_work=args.allow_other_gpu_work,
            )
            profiles[mode] = {
                "runtime": evaluation_runtime(device),
                "gpu_idle_snapshots": {"before": before, "after": after},
                **summary,
            }
            print(f"Recorded CT CPU and CUDA profiler events in {mode} mode.", flush=True)

    write_json(args.out_dir / "ct_profile.json", {
        "stage": "d2_ct_profile",
        "test_set_accessed": False,
        "batch_size": BATCH_SIZE,
        "warmup_per_mode": args.warmup,
        "reported_profiled_forwards_per_mode": 1,
        "other_gpu_work_allowed": args.allow_other_gpu_work,
        "input": {"kind": "synthetic_normal", "frames": 128, "joints": 17, "mask": "limb72", "seed": args.seed},
        "verified_tensor_device": str(device),
        "checkpoint_freeze_sha256": digest(args.revision_freeze),
        "short_checkpoint_sha256": run["short_checkpoint"]["sha256"],
        "long_checkpoint_sha256": run["methods"]["B0"]["checkpoint"]["sha256"],
        "source_sha256": source_hashes(),
        "gpu": gpu,
        "platform": {"system": platform.system(), "kernel_release": platform.release()},
        "operator_rank": "Maximum of self CPU time and self CUDA time in microseconds, grouped by input shape.",
        "kernel_rank": "Inclusive CUDA time in microseconds.",
        "profiles": profiles,
    }, exclusive=True)


if __name__ == "__main__":
    main()
