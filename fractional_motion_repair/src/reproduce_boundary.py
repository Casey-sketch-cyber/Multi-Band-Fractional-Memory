"""Independently refit the predictors and correction, without the archived checkpoints.

Use --smoke for a one-epoch, synthetic CPU example. The full numerical protocol
uses CUDA. Fresh-run identities are distinct from the measured release.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import baseline_train
import boundary_data
import boundary_diagnostics as diagnostics
import boundary_pcr as pcr
from aggregate_boundary import checked_scores, check_optimality
from baseline_test import environment
from boundary_data import AIST_MODELS, ROOT, TRANSFER_MODELS, config_for, require
from boundary_evaluation import WindowGrid, calibrate_velocity
from boundary_experiment import PLAN_SHA, evaluate_partition, fit_partition, initialize_dependencies
from bridge_ablation import TRAINING_SEEDS
from build_lafan1_cache import ARCHIVE_SHA256
from kernel_test import digest, evaluation_runtime, file_record, read_json, source_hashes, verify_file, write_json
from pilot import seed_everything


def fresh_models(cache, ignore, fold, device, folder, jobs, *, synthetic=False):
    """Use the same trainer and split, keeping independent training receipts."""
    split, roster = baseline_train.split_data(cache, fold, ignore)
    if not synthetic:
        reference = ROOT / f"fractional_motion_repair/results/revision/splits/primary/fold{fold}.json"
        require(roster == read_json(reference), "Check the official ignore list and AIST++ release")
    archive = {}
    for method, seed in jobs:
        config = config_for(seed)
        if synthetic:
            config = replace(config, epochs=1)
        path = folder / "models" / f"{method}-{seed}"
        receipt = path / "training_complete.json"
        if not receipt.exists():
            args = argparse.Namespace(cache=cache, fold=fold, ignore_list=ignore, seed=seed,
                                      out_dir=path, device=device)
            baseline_train._train(args, method, config, patience=10)
        row = read_json(receipt)
        require((row["fold"], row["config"], row["patience"], row["test_set_accessed"]) ==
                (fold, asdict(config), 10, False), "Incorrect training manifest")
        require(row["source_sha256"] == source_hashes(), "Source changed")
        require(read_json(path / "revision_split_manifest.json") == roster, "Training split changed")
        require(set(row["methods"]) == {method}, "Wrong model in training receipt")
        verify_file(row["methods"][method]["checkpoint"])
        archive.setdefault(seed, {"methods": {}})["methods"].update(row["methods"])
    return cache, split, archive


def development_splits(cache, fold):
    """Check a fresh build against the archive and its own file hashes.

    Local trigonometric functions and NumPy containers can differ bytewise
    across platforms. The run records its actual file hashes.
    """
    require(fold in range(1, 5), "Development subjects only")
    info = read_json(cache / "cache_summary.json")
    require(info["archive"]["sha256"] == ARCHIVE_SHA256 and info["processed_subjects"] == [1, 2, 3, 4]
            and info["test_set_accessed"] is False, "Rebuild the pinned development cache")
    for name in ("metadata.npz", "motions_f32.npy"):
        require(digest(cache / name) == info["output_sha256"][name], "Corrupted development cache")
    with np.load(cache / "metadata.npz", allow_pickle=False) as meta:
        people, lengths = meta["subjects"], meta["lengths"]
        require(len(people) == 64 and lengths.sum() == 406819 and set(people) == set(range(1, 5))
                and (np.bincount(people)[1:] == [18, 18, 13, 15]).all(), "Wrong development roster")
    calibration = fold % 4 + 1
    return {"train": np.flatnonzero((people != fold) & (people != calibration)),
            "val": np.flatnonzero(people == calibration), "test": np.flatnonzero(people == fold)}


PROTOCOL = ROOT / "fractional_motion_repair/reproduction/boundary/PROTOCOL.md"


def fresh_checks(args, fold, device, data):
    """Replay only the calibration partition from an independent refit."""
    cache, split, archive = data
    directory = args.runs / args.dataset / f"fold{fold}"
    out = args.runs / "diagnostics" / args.dataset / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    frozen = read_json(directory / "frozen.json")
    require(verify_file(frozen["inputs"]) == (directory / "inputs.json").resolve(), "Input mismatch")
    grid = WindowGrid(cache, split["val"], device, calibration=True)
    speed, counts = calibrate_velocity(grid)
    for key, file in frozen["calibrations"].items():
        record = read_json(verify_file(file))
        require(grid.evidence() == record["grid"], "Calibration mask stream changed")
        provenance = {"calibration": file["sha256"], "source": digest(Path(diagnostics.__file__)),
                      "plan": diagnostics.PLAN}
        path = out / (key + ".json")
        if path.exists():
            require(read_json(path)["provenance"] == provenance, "Changed diagnostic inputs")
            continue
        seed_everything(record["seed"])
        model, sha, _ = boundary_data.frozen_predictor(
            record["method"], record["seed"], fold, device, directory / "models" / key, archive)
        require(sha == record["checkpoint_sha256"], "Diagnostic predictor changed")
        rows = list(diagnostics.diagnose(grid, model, record["fit"], speed, counts))
        write_json(path, {"provenance": provenance, "rows": rows}, exclusive=True)
        print("verified", args.dataset, fold, key, flush=True)
        del model


def run_fold(args, fold, device):
    dataset, cache = args.dataset, args.cache.resolve()
    methods = AIST_MODELS if dataset == "aist" else TRANSFER_MODELS
    jobs = list(product(methods, TRAINING_SEEDS))
    folder = args.runs / dataset / f"fold{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    inputs = {n: digest(cache / n) for n in ("metadata.npz", "motions_f32.npy")}
    if dataset == "aist":
        inputs["ignore_list"] = digest(args.ignore_list)
    else:
        inputs["cache_summary"] = digest(cache / "cache_summary.json")
    binding = {"dataset": dataset, "fold": fold, "plan_sha256": PLAN_SHA, "role": "independent_refit",
               "runtime": evaluation_runtime(device), "inputs": inputs, "subject5_accessed": False,
               "public_protocol_sha256": digest(PROTOCOL),
               "dependencies": environment(), "sources": source_hashes()}
    record = folder / "inputs.json"
    if args.stage != "core":
        require((folder / "complete.json").exists(), "Run the full core stage for this fold first")
    if record.exists():
        require(read_json(record) == binding, "Data, device, code or dependencies changed between runs")
    else:
        write_json(record, binding, exclusive=True)
    if dataset == "aist":
        data = fresh_models(cache, args.ignore_list, fold, device, folder, jobs)
    else:
        data = cache, development_splits(cache, fold), None
    _, split, archive = data
    require(sum(map(len, split.values())) == len(set().union(*map(set, split.values()))), "Split overlap")

    def current_inputs(path, index):
        require(dataset == "aist" and path == cache and index == fold, "Unexpected split request")
        return data

    # The archived entry points expect the authors' pre-existing checkpoints
    # and exact GPU build. Supply fresh inputs to their consumers in this
    # process only. All fitting, metrics, freezes and hash checks are shared.
    if args.stage == "core":
        with patch.object(boundary_data, "lafan_inputs", development_splits):
            fit_partition(cache, split, fold, device, folder, jobs, archive)
        evaluate_partition(cache, split, fold, device, folder, jobs, archive)
    elif args.stage == "diagnostics":
        fresh_checks(args, fold, device, data)
    else:
        factory = pcr.load_pcr(args.wheel)
        with patch.object(pcr, "aist_inputs", current_inputs):
            pcr.run(argparse.Namespace(input=cache, runs=args.runs), fold, device, factory, pcr.validate_features())


def smoke(work):
    """Train, freeze and score one BiGRU on generated 17-joint sinusoids."""
    rng = np.random.default_rng(20261215)
    device = torch.device("cpu")
    fold = 1
    jobs = [("bigru", TRAINING_SEEDS[0])]
    lengths = np.full(15, 256, dtype=np.int64)
    names = np.asarray([f"synthetic_ch{i:02d}" for i in range(len(lengths))])
    offsets = np.r_[0, lengths.cumsum()]
    t = np.arange(256)[None, :, None, None]
    angles = rng.uniform(0, 6.28, (len(lengths), 1, 17, 3))
    data = np.sin(t * rng.uniform(.008, .075, angles.shape) + angles)
    np.save(work / "motions_f32.npy", data.reshape(-1, 17, 3).astype(np.float32))
    np.savez(work / "metadata.npz", lengths=lengths, names=names, offsets=offsets)
    ignore = work / "empty.txt"
    ignore.write_bytes(b"")
    folder = work / "synthetic" / f"fold{fold}"
    folder.mkdir(parents=True)
    write_json(folder / "inputs.json", {"role": "synthetic_cpu_example"}, exclusive=True)
    cache, split, archive = fresh_models(work, ignore, fold, device, folder, jobs, synthetic=True)
    fit_partition(cache, split, fold, device, folder, jobs, archive)
    evaluate_partition(cache, split, fold, device, folder, jobs, archive)
    complete = read_json(folder / "complete.json")
    frozen = read_json(verify_file(complete["freeze"]))
    key = f"bigru-{TRAINING_SEEDS[0]}"
    fit = read_json(verify_file(frozen["calibrations"][key]))["fit"]
    gap = check_optimality(fit)
    fresh_checks(argparse.Namespace(runs=work, dataset="synthetic"), fold, device, (cache, split, archive))
    checks = read_json(work / "diagnostics/synthetic" / f"fold{fold}" / (key + ".json"))
    require([row["arm"] for row in checks["rows"]] == list(diagnostics.PROFILES), "Missing gain comparison")
    for file in complete["results"].values():
        record = read_json(verify_file(file))
        checked_scores(record, record["grid"], complete["freeze"]["sha256"])
    print(json.dumps({"role": "synthetic_cpu_example", "training_epochs": 1,
                      "conditions": len(record["cells"]), "optimality_gap": gap,
                      "calibration_reduction": fit["observed_reduction"]}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dataset", choices=("aist", "lafan"))
    p.add_argument("--cache", type=Path)
    p.add_argument("--ignore-list", type=Path)
    p.add_argument("--runs", type=Path)
    p.add_argument("--folds", type=int, nargs="+")
    p.add_argument("--stage", choices=("core", "diagnostics", "pcr"), default="core")
    p.add_argument("--wheel", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    seed_everything(TRAINING_SEEDS[0])
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix="mbc-synthetic-") as tmp:
            smoke(Path(tmp))
        return
    if not (args.runs and args.dataset and args.cache) or (args.dataset == "aist" and not args.ignore_list):
        p.error("Provide --dataset, --cache, --runs and (for AIST++) --ignore-list")
    if args.stage == "pcr" and (args.dataset != "aist" or not args.wheel):
        p.error("PCR uses AIST++ and needs the published --wheel")
    require(torch.cuda.is_available(), "CUDA required for the full protocol. Try --smoke on CPU.")
    protocol = PROTOCOL.read_text(encoding="utf-8")
    require(all(key in protocol for key in (PLAN_SHA, diagnostics.PLAN, pcr.ADDENDUM_SHA)),
            "Unexpected development protocol")
    valid = range(5) if args.dataset == "aist" else range(1, 5)
    folds = list(valid) if args.folds is None else args.folds
    require(len(set(folds)) == len(folds) and set(folds) <= set(valid), "Bad folds")
    args.runs = args.runs.resolve()
    initialize_dependencies(args.runs / f"packages-{args.dataset}-{folds[0]}")
    for fold in folds:
        run_fold(args, fold, torch.device("cuda"))


if __name__ == "__main__":
    main()
