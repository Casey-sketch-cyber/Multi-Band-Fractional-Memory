"""D2 timing of frozen experts and selected baselines without loading any motions."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from benchmark_d2_flops import GFLOP_ESTIMATION, estimate_gflops
from bridge_ablation import MASK_SEEDS
from kernel_test import digest, evaluation_runtime, read_json, source_hashes, verify_file, write_json
from pilot import PilotConfig
from raw_suite import predict
from verify_kernel_inner_parity import FOLD, TRAINING_SEED, configure_runtime, load_router, revision_checkpoint_run


WARMUP = 50
REPETITIONS = 500
MAX_IDLE_UTILIZATION = 10
CUDNN_MODES = {"evaluation": (True, False), "deployment": (False, True)}
DEPLOYMENT_PARITY_STAGE = "d2_deployment_consistency"
DEPLOYMENT_PARITY_TOLERANCE = 1e-4
DEPLOYMENT_PARITY_METHODS = {"CT": "B0", "ECB-U": "B3_K1", "ECB-TGL": "B3_K5"}
NEURAL = ("bigru", "transformer", "patch_transformer", "saits")
METHODS = (
    ("Linear", "linear", "standard"),
    ("PCHIP", "pchip", "standard"),
    ("Hankel", "hankel", "standard"),
    ("BiGRU", "bigru", "standard"),
    ("Transformer", "transformer", "standard"),
    ("Patch Transformer", "patch_transformer", "standard"),
    ("SAITS", "saits", "standard"),
    ("CT", "B0", "standard"),
    ("ECB-U", "B3_K1", "standard"),
    ("ECB-TGL", "B3_K5", "uncached_reference"),
    ("ECB-TGL", "B3_K5", "cached_fused"),
)


@contextmanager
def cudnn_settings(mode: str):
    deterministic, benchmark = CUDNN_MODES[mode]
    cudnn = torch.backends.cudnn
    previous = cudnn.deterministic, cudnn.benchmark
    try:
        cudnn.deterministic, cudnn.benchmark = deterministic, benchmark
        yield
    finally:
        cudnn.deterministic, cudnn.benchmark = previous


def load_source_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the pinned source module {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def baseline_inputs(args, run: dict):
    selection = read_json(args.baseline_selection)
    selection_sha = digest(args.baseline_selection)
    winners = selection.get("winners", {})
    if selection.get("test_set_accessed") is not False or any(method not in winners for method in (*NEURAL, "hankel")):
        raise ValueError("Expected registered inner-validation baseline selections")
    snapshot = args.baseline_source.resolve(strict=True)
    baseline_shas = {
        name: digest(snapshot / name)
        for name in ("baseline_train.py", "external_baselines.py", "pilot.py", "raw_suite.py", "run_suite.py")
    }
    local = Path(__file__).parent
    for name in ("pilot.py", "raw_suite.py", "run_suite.py"):
        if digest(local / name) != baseline_shas[name]:
            raise ValueError(f"The timing source differs from the baseline snapshot for {name}")

    records = {}
    for method in NEURAL:
        directory = args.baseline_runs / f"fold{FOLD}" / f"seed{TRAINING_SEED}" / method
        receipt_path = directory / "training_complete.json"
        receipt = read_json(receipt_path)
        if (
            (receipt.get("fold"), receipt.get("seed")) != (FOLD, TRAINING_SEED)
            or receipt.get("test_set_accessed") is not False
            or receipt.get("selection_sha256") != selection_sha
            or receipt.get("candidate_id") != winners[method]["candidate_id"]
            or set(receipt.get("methods", {})) != {method}
            or any(receipt["source_sha256"].get(name) != sha for name, sha in baseline_shas.items())
            or read_json(directory / "revision_split_manifest.json") != run["split"]
        ):
            raise ValueError(f"Selected inner-validation training metadata differs for {method}")
        checkpoint = receipt["methods"][method]["checkpoint"]
        checkpoint_path = verify_file(checkpoint)
        if checkpoint_path.resolve() != (directory / f"{method}_best.pt").resolve():
            raise ValueError(f"Selected checkpoint is outside its expected run for {method}")
        records[method] = {
            "path": checkpoint_path,
            "sha256": checkpoint["sha256"],
            "receipt_sha256": digest(receipt_path),
            "selected_epoch_cap": receipt["config"]["epochs"],
        }
    window = winners["hankel"]["hankel_window"]
    rank = winners["hankel"]["hankel_rank"]
    if (window, rank) not in ((12, 2), (12, 4), (24, 2), (24, 4)):
        raise ValueError("Hankel configuration is outside the registered grid")
    load_source_module("external_baselines", snapshot / "external_baselines.py")
    baseline = load_source_module("_d2_baseline_train", snapshot / "baseline_train.py")
    config = PilotConfig(seed=TRAINING_SEED, hankel_window=window, hankel_rank=rank)
    return baseline, config, selection_sha, baseline_shas, records


def gpu_identity(device: torch.device) -> tuple[str, dict]:
    if device.type != "cuda" or torch.cuda.device_count() != 1:
        raise ValueError("D2 timing requires one visible, dedicated RTX A6000")
    name = torch.cuda.get_device_name(device)
    if "RTX A6000" not in name:
        raise ValueError(f"D2 timing requires an RTX A6000; found {name}")
    nvidia = shutil.which("nvidia-smi")
    if nvidia is None:
        wsl = Path("/usr/lib/wsl/lib/nvidia-smi")
        if not wsl.is_file():
            raise FileNotFoundError("nvidia-smi is required to record the driver and GPU allocation")
        nvidia = str(wsl)
    rows = subprocess.check_output(
        [nvidia, "--query-gpu=index,uuid,name,driver_version,pci.bus_id", "--format=csv,noheader"],
        text=True, timeout=15,
    )
    devices = [tuple(part.strip() for part in row) for row in csv.reader(rows.splitlines())]
    torch_uuid = str(getattr(torch.cuda.get_device_properties(device), "uuid", "")).lower()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    matching = [
        row for row in devices
        if (torch_uuid and row[1].lower().removeprefix("gpu-") == torch_uuid.removeprefix("gpu-"))
        or (visible.startswith("GPU-") and row[1].startswith(visible))
    ]
    if not matching and len(devices) == 1:
        matching = devices
    if not matching and visible.isdecimal() and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
        matching = sorted(devices, key=lambda row: row[4])[int(visible):int(visible) + 1]
    if len(matching) != 1 or matching[0][2] != name:
        raise ValueError("Could not match the visible CUDA device to a unique RTX A6000 allocation")
    index, uuid, _, driver, bus_id = matching[0]
    return nvidia, {
        "index": int(index), "uuid": uuid, "name": name, "driver_version": driver, "pci_bus_id": bus_id,
    }


def gpu_processes(nvidia: str, uuid: str) -> dict:
    result = subprocess.run(
        [nvidia, "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15, check=False,
    )
    rows = [tuple(field.strip() for field in row) for row in csv.reader(result.stdout.splitlines()) if row]
    if result.returncode or any(len(row) != 2 or not row[0].startswith("GPU-") or not row[1].isdecimal() for row in rows):
        return {"available": False, "reason": "compute_process_query_unavailable", "tool_exit_code": result.returncode}
    own_pid = os.getpid()
    own_devices = {gpu for gpu, pid in rows if int(pid) == own_pid}
    foreign_pids = {int(pid) for _, pid in rows} - {own_pid}
    return {
        "available": True,
        "own_pid_present": bool(own_devices),
        "own_pid_attributed_to_assigned_gpu_only": own_devices == {uuid},
        "foreign_process_count": len(foreign_pids),
    }


def gpu_idle_snapshot(
    nvidia: str, uuid: str, name: str, when: str, device: torch.device, *, allow_other_gpu_work: bool = False,
) -> dict:
    torch.cuda.synchronize(device)
    snapshot = gpu_processes(nvidia, uuid)
    if snapshot.get("foreign_process_count", 0) and not allow_other_gpu_work:
        raise RuntimeError(f"The workstation has a foreign GPU compute process {when} {name}")
    if not snapshot["available"] and "microsoft" not in platform.release().lower():
        raise RuntimeError(f"GPU process attribution is unavailable {when} {name}")
    # NVML's utilization sample must exclude our most recent forward.
    time.sleep(1.5)
    output = subprocess.check_output(
        [nvidia, "--query-gpu=uuid,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    )
    utilization = {}
    for device_uuid, value in csv.reader(output.splitlines(), skipinitialspace=True):
        if not value.strip().isdecimal():
            raise RuntimeError(f"GPU utilization is unavailable {when} {name}")
        utilization[device_uuid.strip()] = int(value)
    if len(utilization) != 2 or uuid not in utilization:
        raise RuntimeError("D2 requires idle snapshots for both workstation GPUs")
    relevant_utilization = utilization[uuid] if allow_other_gpu_work else max(utilization.values())
    if relevant_utilization > MAX_IDLE_UTILIZATION:
        raise RuntimeError(f"The workstation GPU utilization was {utilization} {when} {name}")
    snapshot["workstation_gpu_utilization_percent"] = utilization
    return snapshot


def measure_method(spec, mode, args, device, run, baseline, config, checkpoints, measure, count_parameters):
    name, method, implementation = spec
    measured_device = torch.device("cpu") if method == "pchip" else device
    checkpoint_sha = ""
    short_sha = ""
    memory = None
    if method in ("linear", "hankel"):
        model = partial(predict, method, config=config)
    elif method == "pchip":
        model = baseline.load_method(method, config, None, measured_device)
    elif method in NEURAL:
        checkpoint_sha = checkpoints[method]["sha256"]
        model = baseline.load_method(method, config, checkpoints[method]["path"], measured_device)
    else:
        variant = "continued" if method == "B0" else method
        model, memory = load_router(run, method, variant, measured_device)
        checkpoint_sha = run["methods"][method]["checkpoint"]["sha256"]
        short_sha = run["short_checkpoint"]["sha256"]

    context = (
        patch.object(memory, "use_fused_inference", True)
        if implementation == "cached_fused" else nullcontext()
    )
    with context:
        batch1 = measure(model, 1, WARMUP, REPETITIONS, measured_device, args.seed)
        batch32 = measure(model, 32, WARMUP, REPETITIONS, measured_device, args.seed)
    return {
        "method": name, "implementation": implementation, "cudnn_mode": mode,
        "device": torch.cuda.get_device_name(device) if measured_device.type == "cuda" else "CPU",
        "device_type": measured_device.type, "fold": FOLD, "training_seed": TRAINING_SEED,
        "estimated_gflop_per_window": estimate_gflops(model, method, memory, config),
        "trainable_parameters": count_parameters(model, True) if isinstance(model, torch.nn.Module) else 0,
        "total_parameters": count_parameters(model, False) if isinstance(model, torch.nn.Module) else 0,
        "batch1_median_ms_per_window": batch1["median_ms_per_window"],
        "batch1_iqr_ms_per_window": batch1["iqr_ms_per_window"],
        "batch32_median_ms_per_window": batch32["median_ms_per_window"],
        "batch32_iqr_ms_per_window": batch32["iqr_ms_per_window"],
        "batch32_peak_allocated_mib": batch32["peak_allocated_mib"] if measured_device.type == "cuda" else None,
        "warmup": WARMUP, "repetitions": REPETITIONS,
        "checkpoint_sha256": checkpoint_sha, "short_checkpoint_sha256": short_sha,
    }


def compare_fused(rows: list[dict]) -> dict:
    comparisons = {}
    for mode in CUDNN_MODES:
        reference, fused = [row for row in rows if row["cudnn_mode"] == mode and row["method"] == "ECB-TGL"]
        fields = [f"batch{batch}_median_ms_per_window" for batch in (1, 32)]
        comparisons[mode] = {
            "fused_no_slower_at_both_batch_sizes": all(fused[field] <= reference[field] for field in fields),
            "fused_to_reference_latency_ratio": {
                str(batch): fused[field] / reference[field] for batch, field in zip((1, 32), fields)
            },
        }
    return comparisons


def require_deployment_parity(
    path: Path, freeze_sha256: str, split_sha256: str, run: dict, sources: dict,
) -> dict:
    raw = path.read_bytes()
    evidence = json.loads(raw)
    expected = {
        "stage": DEPLOYMENT_PARITY_STAGE, "fold": FOLD, "training_seed": TRAINING_SEED,
        "windows": 938, "sequences": 150, "condition": "mixed", "mask_seed": MASK_SEEDS["mixed"],
        "checkpoint_freeze_sha256": freeze_sha256, "split_sha256": split_sha256,
        "short_checkpoint_sha256": run["short_checkpoint"]["sha256"],
        "mpjpe_relative_tolerance": DEPLOYMENT_PARITY_TOLERANCE, "source_sha256": sources,
    }
    if (
        any(evidence.get(key) != value for key, value in expected.items())
        or evidence.get("passed") is not True or evidence.get("test_set_accessed") is not False
        or set(evidence.get("methods", {})) != set(DEPLOYMENT_PARITY_METHODS)
        or set(evidence.get("runtime_by_cudnn_mode", {})) != set(CUDNN_MODES)
    ):
        raise ValueError("Expected passing deployment parity for the registered fold, windows and source")
    for mode, (deterministic, benchmark) in CUDNN_MODES.items():
        runtime = evidence["runtime_by_cudnn_mode"][mode]
        if (
            runtime["device_type"] != "cuda" or runtime["default_dtype"] != "torch.float32"
            or runtime["autocast_enabled"] is not False
            or runtime["matmul_allow_tf32"] is not False or runtime["cudnn_allow_tf32"] is not True
            or runtime["cudnn_deterministic"] is not deterministic or runtime["cudnn_benchmark"] is not benchmark
        ):
            raise ValueError(f"Deployment parity used unexpected runtime settings for {mode}")
    for name, method in DEPLOYMENT_PARITY_METHODS.items():
        row = evidence["methods"][name]
        reference = row["evaluation_mpjpe_window_mean"]
        deployment = row["deployment_mpjpe_window_mean"]
        maximum = row["max_abs_output_difference"]
        relative = row["mpjpe_relative_difference"]
        if (
            row["passed"] is not True or row["long_checkpoint_sha256"] != run["methods"][method]["checkpoint"]["sha256"]
            or not all(math.isfinite(x) for x in (reference, deployment, maximum, relative))
            or reference <= 0 or min(deployment, maximum, relative) < 0
            or relative > DEPLOYMENT_PARITY_TOLERANCE
            or not math.isclose(relative, abs(deployment - reference) / reference, rel_tol=1e-9, abs_tol=1e-15)
        ):
            raise ValueError(f"Deployment parity check did not pass for {name}")
    return {"sha256": hashlib.sha256(raw).hexdigest(), "evidence": evidence}


def benchmark_d2(args, device: torch.device, measure, count_parameters, write_csv) -> None:
    frozen = read_json(args.revision_freeze)
    run = revision_checkpoint_run(frozen)
    freeze_sha256 = digest(args.revision_freeze)
    split_sha256 = hashlib.sha256(
        json.dumps(run["split"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    sources = source_hashes()
    deployment_parity = require_deployment_parity(
        args.deployment_parity, freeze_sha256, split_sha256, run, sources,
    )
    configure_runtime(device, TRAINING_SEED)
    nvidia, gpu = gpu_identity(device)
    probe = torch.zeros(1, device=device)
    torch.cuda.synchronize(device)
    del probe
    baseline, config, selection_sha, baseline_shas, checkpoints = baseline_inputs(args, run)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    checks, rows, runtime = [], [], {}
    for mode in CUDNN_MODES:
        with cudnn_settings(mode):
            runtime[mode] = evaluation_runtime(device)
            for spec in METHODS:
                name, _, implementation = spec
                identity = {"method": name, "implementation": implementation, "cudnn_mode": mode}
                before = gpu_idle_snapshot(nvidia, gpu["uuid"], name, "before", device)
                checks.append({**identity, "when": "before", **before})
                row = measure_method(spec, mode, args, device, run, baseline, config, checkpoints, measure, count_parameters)
                rows.append(row)
                print(json.dumps(row, allow_nan=False), flush=True)
                torch.cuda.empty_cache()
                after = gpu_idle_snapshot(nvidia, gpu["uuid"], name, "after", device)
                checks.append({**identity, "when": "after", **after})
    output = args.out_dir / "efficiency.csv"
    write_csv(output, rows)
    environment = {
        "stage": "d2_dual_cudnn_efficiency", "test_set_accessed": False,
        "gpu": gpu, "runtime_by_cudnn_mode": runtime,
        "publication_modes": {"paper_efficiency": "deployment", "supplement_efficiency": "evaluation", "accuracy": "evaluation"},
        "deployment_parity": deployment_parity,
        "platform": {
            "host": "Windows + WSL2" if "wsl2" in platform.release().lower() else platform.system(),
            "system": platform.system(), "kernel_release": platform.release(),
        },
        "warmup": WARMUP, "repetitions": REPETITIONS, "batch_sizes": [1, 32],
        "input": {"kind": "synthetic_normal", "frames": 128, "joints": 17, "mask": "limb72", "seed": args.seed},
        "latency": "CUDA synchronize immediately before and after forward; divide batch time by batch size",
        "iqr": "75th percentile minus 25th percentile",
        "peak_memory": "torch.cuda.max_memory_allocated in MiB after reset following batch-32 warmup; includes live model and inputs",
        "trainable_parameters": "Parameters with requires_grad enabled in the evaluation model; total parameters reported separately",
        "estimated_gflop_per_window": GFLOP_ESTIMATION,
        "fused_comparison_by_cudnn_mode": compare_fused(rows),
        "pchip_note": "PCHIP uses resident CPU arrays and is timed as a CPU row; no GPU peak memory",
        "kernel_paths": {"uncached_reference": "original per-band convolution and coefficient calculation",
                         "cached_fused": "inference coefficient cache and grouped convolution after warmup"},
        "baseline_selection_sha256": selection_sha,
        "baseline_source_sha256": baseline_shas,
        "baseline_checkpoints": {
            method: {key: value for key, value in record.items() if key != "path"}
            for method, record in checkpoints.items()
        },
        "hankel": {"window": config.hankel_window, "rank": config.hankel_rank},
        "checkpoint_freeze_sha256": freeze_sha256,
        "split_sha256": split_sha256,
        "source_sha256": sources, "efficiency_csv_sha256": digest(output),
        "scipy_version": importlib.metadata.version("scipy"),
        "pypots_version": importlib.metadata.version("pypots"),
        "gpu_process_snapshots": checks,
        "gpu_idle_checks": {
            "max_utilization_percent": MAX_IDLE_UTILIZATION,
            "scope": "Both workstation GPUs, before and after every method, outside timing",
            "wsl_note": "WSL can mirror CUDA PIDs across GPUs; the process check counts unique foreign PIDs across the workstation.",
        },
    }
    write_json(args.out_dir / "efficiency_environment.json", environment, exclusive=True)
