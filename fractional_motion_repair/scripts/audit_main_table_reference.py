"""Check the approved T3.3 inputs and fold geometry before opening motions."""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import torch


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def emit(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def verify_reference(tree, reference_path, c_summary, out):
    from baseline_approval import require_main_approval
    from bridge_ablation import CONDITIONS, MASK_SEEDS, TRAINING_SEEDS
    from kernel_inference import BOOTSTRAP_REPETITIONS, BOOTSTRAP_SEED, ENDPOINTS
    from kernel_test import METHODS, STAGE
    from raw_suite import RawWindowDataset
    from revision_splits import revision_split

    approval = require_main_approval(tree)
    approval_text = (tree / approval["path"]).read_text(encoding="utf-8")
    approved = dict(re.findall(r"\| `(baseline_[a-z0-9_]+\.(?:csv|json))` \| `([0-9a-f]{64})` \|", approval_text))
    expected = {
        "baseline_grid.csv", "baseline_selection.json", "baseline_training_histories.csv",
        "baseline_convergence.csv", "baseline_convergence_manifest.json", "baseline_cap300_validation_summary.csv",
    }
    revision = tree / "fractional_motion_repair/results/revision"
    assert set(approved) == expected and all(digest(revision / name) == sha for name, sha in approved.items())
    assert digest(tree / approval["path"]) == approval["sha256"]
    reference, manifest = read(reference_path), read(c_summary / "kernel_test_manifest.json")
    assert reference["stage"] == manifest["stage"] == STAGE and manifest["test_set_accessed"] is True
    assert reference["models_frozen"] is True and reference["test_set_accessed"] is False
    assert digest(reference_path) == manifest["freeze_sha256"]
    assert digest(c_summary / "kernel_ablation.csv") == manifest["result_sha256"]
    assert digest(c_summary / "kernel_sequence_results.csv") == manifest["sequence_result_sha256"]
    assert reference["evaluation_source_sha256"]["raw_suite.py"] == digest(tree / "fractional_motion_repair/src/raw_suite.py")
    assert (reference["frames"], reference["stride"], reference["batch_size"], reference["num_workers"]) == (128, 128, 32, 0)
    assert reference["training_seeds"] == list(TRAINING_SEEDS) == [20261201, 20261202, 20261203]
    assert reference["mask_seeds"] == MASK_SEEDS == {name: 20271101+i for i,name in enumerate(CONDITIONS)}
    assert ENDPOINTS == {"L": ("limb60", "limb72", "limb84", "limb96"), "W": ("temporal32", "temporal48")}
    protocol = Path(reference["protocol"]["path"])
    assert digest(protocol) == reference["protocol"]["sha256"]
    inference_path = revision / "kernel_inference_manifest.json"
    inference = read(inference_path)
    assert inference["freeze_sha256"] == manifest["freeze_sha256"]
    assert inference["sequence_result_sha256"] == manifest["sequence_result_sha256"]
    assert (inference["bootstrap_repetitions"], inference["bootstrap_seed"]) == (BOOTSTRAP_REPETITIONS, BOOTSTRAP_SEED) == (10000, 20261114)
    assert inference["source_sha256"]["kernel_inference.py"] == digest(tree / "fractional_motion_repair/src/kernel_inference.py")

    cache = Path(reference["raw_cache_dir"])
    metadata = Path(reference["metadata"]["path"])
    ignore = Path(reference["ignore_list"]["path"])
    assert metadata == cache / "metadata.npz"
    assert digest(metadata) == reference["metadata"]["sha256"] and digest(ignore) == reference["ignore_list"]["sha256"]
    with np.load(metadata, allow_pickle=False) as archive:
        names = archive["names"].astype(str)
        lengths = archive["lengths"]
    runs = {(run["fold"], run["seed"]): run for run in reference["runs"]}
    assert len(reference["runs"]) == len(runs) == 15 and set(runs) == set(product(range(5), TRAINING_SEEDS))
    folds, counts_by_name = {}, {}
    for fold in range(5):
        split_indices, split = revision_split(names, fold, ignore)
        indices = [int(i) for i in split_indices["test"] if lengths[i] >= 128]
        sequence_names = names[indices].tolist()
        for seed in TRAINING_SEEDS:
            run = runs[fold, seed]
            assert (run["split"], run["eligible_test_indices"], run["eligible_test_sequences"]) == (split, indices, sequence_names)
        dataset = RawWindowDataset(cache, np.asarray(indices), 128, mode="fixed", seed=TRAINING_SEEDS[0], stride=128)
        by_index = Counter(index for index, _ in dataset.records)
        assert all(by_index[index] == (int(lengths[index])+127)//128 for index in indices)
        assert set(by_index) == set(indices)
        counts_by_name[fold] = {name: (index, by_index[index]) for name, index in zip(sequence_names, indices, strict=True)}
        folds[str(fold)] = {
            "sequences": len(indices), "windows": len(dataset), "test_indices_sha256": canonical(indices),
            "test_sequence_order_sha256": canonical(sequence_names),
            "fixed_ordered_window_records_sha256": canonical(dataset.records),
            "split_sha256": canonical(split),
        }
        assert len(indices) == inference["outer_fold_sequences"][str(fold)]

    expected_cells = set(product(range(5), TRAINING_SEEDS, METHODS, CONDITIONS))
    cells = set()
    with (c_summary / "kernel_ablation.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            fold, seed = int(row["fold"]), int(row["seed"])
            key = fold, seed, row["method"], row["condition"]
            assert key in expected_cells and key not in cells
            assert int(row["mask_seed"]) == MASK_SEEDS[row["condition"]]
            assert int(float(row["test_windows"])) == folds[str(fold)]["windows"]
            assert int(float(row["test_sequences"])) == folds[str(fold)]["sequences"]
            assert "mpjpe_window_mean" in row
            cells.add(key)
    assert cells == expected_cells and len(cells) == manifest["rows"]
    sequence_cells = Counter()
    with (c_summary / "kernel_sequence_results.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            fold, seed = int(row["fold"]), int(row["seed"])
            key = fold, seed, row["method"], row["condition"]
            assert key in cells and int(row["mask_seed"]) == MASK_SEEDS[row["condition"]]
            assert counts_by_name[fold][row["sequence"]] == (int(float(row["sequence_index"])), int(float(row["windows"])))
            sequence_cells[key] += 1
    assert sum(sequence_cells.values()) == manifest["sequence_rows"]
    assert set(sequence_cells) == expected_cells and all(n == folds[str(key[0])]["sequences"] for key,n in sequence_cells.items())
    emit(out, {
        "stage": "d1b_milestone_c_reference_agreement", "passed": True, "test_motion_accessed": False,
        "approval": approval, "approved_evidence_sha256": approved,
        "kernel_freeze_sha256": manifest["freeze_sha256"], "kernel_test_manifest_sha256": digest(c_summary / "kernel_test_manifest.json"),
        "kernel_aggregate_sha256": manifest["result_sha256"], "kernel_sequence_summary_sha256": manifest["sequence_result_sha256"],
        "kernel_inference_manifest_sha256": digest(inference_path),
        "folds": folds, "frames": 128, "stride": 128, "batch_size": 32, "num_workers": 0,
        "fixed_tail_aligned_window": True, "training_seeds": list(TRAINING_SEEDS),
        "mask_seeds": MASK_SEEDS, "endpoints": ENDPOINTS, "primary_metric": "mpjpe_window_mean",
        "aggregation": "Average windows within sequence, average seeds and endpoint conditions within sequence, then equally weight sequences.",
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS, "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_unit": "genre/choreography cluster", "audit_source_sha256": digest(Path(__file__)),
    })


def runtime_probe(c_summary, out):
    from kernel_test import evaluation_runtime
    from pilot import seed_everything

    seed_everything(20261201)
    device = torch.device("cuda")
    torch.zeros(1, device=device)
    torch.cuda.synchronize(device)
    runtime = evaluation_runtime(device)
    records = read(c_summary / "kernel_test_manifest.json")["runtime_by_run"]
    assert len(records) == 15 and all(runtime == {k:v for k,v in row.items() if k not in {"fold","seed"}} for row in records)
    assert runtime["cudnn_deterministic"] is True and runtime["cudnn_benchmark"] is False
    emit(out, {"runtime": runtime, "gpu_uuid": str(torch.cuda.get_device_properties(device).uuid), "test_motion_accessed": False})


def seal(freeze_path, reference_path, audit_path, gpu_probes):
    freeze, reference, audit = map(read, (freeze_path, reference_path, audit_path))
    assert list(freeze_path.parent.iterdir()) == [freeze_path]
    assert "reference_agreement" not in freeze and freeze["test_set_accessed"] is False and audit["passed"] is True
    assert freeze["approval"] == audit["approval"] and freeze["reference_kernel_freeze"]["sha256"] == audit["kernel_freeze_sha256"]
    assert freeze["reference_kernel_manifest"]["sha256"] == audit["kernel_test_manifest_sha256"]
    assert all(freeze[key] == reference[key] == audit[key] for key in (
        "frames", "stride", "batch_size", "num_workers", "training_seeds", "mask_seeds",
    ))
    ref = {(row["fold"], row["seed"]):row for row in reference["runs"]}
    assert len(freeze["runs"]) == len(ref) == 15
    for row in freeze["runs"]:
        c = ref[row["fold"], row["seed"]]
        assert all(row[key] == c[key] for key in ("eligible_test_indices", "eligible_test_sequences", "split"))
        fold = audit["folds"][str(row["fold"])]
        assert canonical(row["eligible_test_indices"]) == fold["test_indices_sha256"]
        assert len(row["eligible_test_indices"]) == fold["sequences"]
    assert len({read(path)["gpu_uuid"] for path in gpu_probes}) == 2
    freeze["reference_agreement"] = {"sha256": digest(audit_path), "folds": audit["folds"], "passed": True}
    freeze["approved_evidence_sha256"] = audit["approved_evidence_sha256"]
    freeze["runtime_preflight"] = [read(path) for path in gpu_probes]
    temp = freeze_path.with_suffix(".sealed.json")
    emit(temp, freeze)
    temp.replace(freeze_path)
    print(json.dumps({"sealed_freeze_sha256": digest(freeze_path), "reference_agreement_sha256": digest(audit_path), "test_set_accessed": False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("verify", "runtime", "seal"))
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--c-freeze", required=True, type=Path)
    parser.add_argument("--c-summary", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--gpu-probes", type=Path, nargs=2)
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout / "fractional_motion_repair/src"))
    if args.phase == "verify":
        verify_reference(args.checkout, args.c_freeze, args.c_summary, args.out)
    elif args.phase == "runtime":
        runtime_probe(args.c_summary, args.out)
    else:
        seal(args.freeze, args.c_freeze, args.out, args.gpu_probes)


if __name__ == "__main__":
    main()
