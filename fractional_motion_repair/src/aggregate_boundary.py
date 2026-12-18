"""Check split receipts and release aggregate data for monotone boundary correction."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from boundary_data import AIST_MODELS, TRANSFER_MODELS, require
from boundary_evaluation import ARMS, GROUPS, METRICS, PRIMARY
from boundary_experiment import PLAN_SHA
from bridge_ablation import CONDITIONS, TRAINING_SEEDS
from kernel_test import digest, read_json, verify_file, write_json
from pilot import choreography_group

BOOTSTRAPS = 10_000
BOOT_SEED = 20261114
SCOPES = {**GROUPS, **{c: (c,) for c in CONDITIONS}}


def checked_scores(record, grid, freeze_sha):
    require(record["grid"] == grid and record["freeze_sha256"] == freeze_sha, "Different evaluation stream")
    cells = record["cells"]
    require([row["condition"] for row in cells] == list(CONDITIONS), "Incomplete condition grid")
    names = cells[0]["names"]
    require(len(set(names)) == len(names) == grid["sequences"], "Sequence identity mismatch")
    require(hashlib.sha256("\n".join(names).encode()).hexdigest() == grid["roster_sha256"], "Roster mismatch")
    arms = list(ARMS) if record["seed"] else ["linear", "pchip"]
    require(all(r["names"] == names and r["metrics"] == list(METRICS) and r["arms"] == arms
                for r in cells), "Changed metric or sequence order")
    totals = np.asarray([r["totals"] for r in cells], dtype=np.float64)
    support = np.asarray([r["support"] for r in cells], dtype=np.int64)
    require(np.all(np.isfinite(totals)) and (totals >= 0).all() and (support[..., :5] > 0).all()
            and (support[:, :, 0].sum(axis=1) == grid["windows"]).all(), "Bad evaluation support")
    values = np.divide(totals, support[:, :, None, :], out=np.full_like(totals, np.nan),
                       where=support[:, :, None, :] > 0)
    return names, support, values


def check_optimality(fit):
    """Use an independent linear program to check the variational inequality."""
    a, b = np.asarray(fit["objective"])
    groups = np.asarray(fit["protected"])
    w, caps = (np.asarray(fit["curves"][name]) for name in ("monotone", "caps"))
    change = np.asarray(fit["changes"])
    require(w[0] == 0 and np.all(w[1:] >= 0) and np.all(w <= caps) and np.all(np.diff(w[1:]) <= 0),
            "Infeasible coefficients")
    bound = groups[:, :, 0] * w**2 - groups[:, :, 1] * w
    require(change.max() < 1e-11 and bound.max() < 1e-11 and np.max(change - bound) < 1e-11,
            "Invalid stratified certificate")
    base = np.asarray([.125] * 4 + [.25] * 2)
    require(np.allclose(base @ groups[:, 0].reshape(len(PRIMARY), -1), np.r_[a, b], atol=1e-13, rtol=0),
            "Calibration objective does not match its strata")
    actual = base @ change[:, 0]
    require(np.cumsum((actual + a * w**2)[::-1]).max() < 1e-11, "Tail certificate failed")
    gradient = (2 * a * w - b)[1:]
    chain = np.diff(np.eye(gradient.size), axis=0)
    problem = linprog(gradient * 1e6, A_ub=chain, b_ub=np.zeros(len(chain)),
                      bounds=list(zip(np.zeros(gradient.size), caps[1:])), method="highs")
    require(problem.success, "Variational check failed")
    gap = max(0., float(gradient @ w[1:] - problem.fun / 1e6))
    require(gap < 1e-10, "Profile is not optimal for its calibration quadratic")
    return gap


def record_fit(tables, common, fit_record, folder, key):
    fit = fit_record["fit"]
    gap = check_optimality(fit)
    curves = fit["curves"]
    w = np.asarray(curves["monotone"])
    positive = np.flatnonzero(w > 0)
    row = {**common, "parameters": fit_record["parameters"], "epoch": fit_record["selected_epoch"],
           "calibration_sequences": fit_record["grid"]["sequences"],
           "calibration_windows": fit_record["grid"]["windows"], "speed": fit["velocity_factor"],
           "first_gain": w[1], "positive_depths": len(positive), "gain_mass": w.sum(),
           "observed_reduction": fit["observed_reduction"], "certified_reduction": fit["certified_reduction"],
           "max_protected_increase": fit["max_protected_increase"], "optimality_gap": gap,
           "fit_seconds": fit_record["seconds"], "checkpoint_sha256": fit_record["checkpoint_sha256"]}
    tables["fits"].append(row)
    for depth in range(1, len(w)):
        tables["profiles"].append({**common, "depth": depth, **{k: v[depth] for k, v in curves.items()},
                                   "quadratic": fit["objective"][0][depth], "linear": fit["objective"][1][depth]})
    for detail in fit_record["timing"]:
        tables["timing"].append({**common, **detail})
    if common["dataset"] == "lafan":
        receipt = read_json(folder / "models" / key / "receipt.json")
        check = verify_file(receipt["checkpoint"])
        require(digest(check) == fit_record["checkpoint_sha256"], "LaFAN1 weight changed")
        intent = read_json(verify_file(receipt["intent"]))
        history = read_json(verify_file(receipt["history"]))["epochs"]
        require(len(history) == receipt["epochs"] and not intent["subject5_accessed"], "Bad training receipt")
        tables["training"].append({**common, "train_windows": intent["train_windows"],
                                   "selection_windows": intent["select_windows"], "epochs": len(history),
                                   "selected_epoch": receipt["selected_epoch"], "amp_skips": receipt["amp_skips"],
                                   "started": intent["started"], "completed": receipt["completed"]})


def scope_scores(values, conditions):
    indices = [CONDITIONS.index(name) for name in conditions]
    return values[indices].mean(axis=0)


def numeric_means(values):
    return {metric: float(column[np.isfinite(column)].mean()) if np.isfinite(column).any() else ""
            for metric, column in zip(METRICS, values.T, strict=True)}


def split_results(folder, dataset, fold, methods, tables):
    complete = read_json(folder / "complete.json")
    freeze_path = verify_file(complete["freeze"])
    record = read_json(freeze_path)
    identity = read_json(verify_file(record["inputs"]))
    require((identity["dataset"], identity["fold"], identity["plan_sha256"], identity["subject5_accessed"])
            == (dataset, fold, PLAN_SHA, False), "Bad input record")
    keys = {f"{method}-{seed}" for method in methods for seed in TRAINING_SEEDS}
    require(keys == set(record["calibrations"]) and keys | {"interpolation-0"} == set(complete["results"]),
            "Incomplete model grid")
    scores = defaultdict(list)
    evaluation_grid = calibration_grid = reference_support = roster = None
    for key, item in complete["results"].items():
        result = read_json(verify_file(item))
        method, seed = result["method"], result["seed"]
        require(f"{method}-{seed}" == key, "Mislabeled model")
        common = {"dataset": dataset, "fold": fold, "backbone": method, "seed": seed}
        if seed:
            fit = read_json(verify_file(record["calibrations"][key]))
            calibration_grid = calibration_grid or fit["grid"]
            require((fit["method"], fit["seed"], fit["grid"]) == (method, seed, calibration_grid),
                    "Different calibration streams")
            record_fit(tables, common, fit, folder, key)
        evaluation_grid = evaluation_grid or result["grid"]
        names, support, values = checked_scores(result, evaluation_grid, complete["freeze"]["sha256"])
        if roster is None:
            roster, reference_support = names, support
        require(names == roster and np.array_equal(support, reference_support), "Unpaired evaluation")
        for index, arm in enumerate(result["cells"][0]["arms"]):
            data = values[:, :, index]
            scores[method, arm].append(data)
            for group, conditions in GROUPS.items():
                grouped = scope_scores(data, conditions)
                tables["splits"].append({**common, "arm": arm, "scope": group, "n": len(names),
                                         **numeric_means(grouped)})
    pooled = {key: np.mean(items, axis=0) for key, items in scores.items()}
    evidence = {"dataset": dataset, "fold": fold, "role": identity["role"], "runtime": identity["runtime"],
                "evaluation": evaluation_grid, "calibration": calibration_grid, "sources": identity["sources"],
                "dependencies": identity["dependencies"], "input_hashes": identity["inputs"],
                "freeze_sha256": digest(freeze_path), "complete_sha256": digest(folder / "complete.json"),
                "results_sha256": {k: v["sha256"] for k, v in complete["results"].items()},
                "fits_sha256": {k: v["sha256"] for k, v in record["calibrations"].items()}}
    return roster, pooled, evidence


def cluster_draws(names):
    labels = [choreography_group(n)[1] for n in names]
    groups, inverse = np.unique(labels, return_inverse=True)
    require(len(groups) == 197, "Unexpected choreography count")
    generator = np.random.default_rng(BOOT_SEED)
    draws = generator.integers(len(groups), size=(BOOTSTRAPS, len(groups)))
    weights = np.zeros((BOOTSTRAPS, len(groups)), dtype=np.float64)
    np.add.at(weights, (np.arange(BOOTSTRAPS)[:, None], draws), 1.)
    return weights, inverse.reshape(-1)


def paired_effects(dataset, scope, grouped, models, tables, draws):
    labels, samples = [], []
    for method in models:
        target = grouped[method, "monotone"]
        for key, base in grouped.items():
            if key == (method, "monotone") or (key[0] not in (method, "interpolation") and key[1] != "original"):
                continue
            for j, metric in enumerate(METRICS[:5]):
                labels.append((method, key[0], key[1], metric))
                samples.append(np.column_stack((base[:, j], target[:, j])))
    matrix = np.stack(samples, axis=1)
    require(np.isfinite(matrix).all() and np.all(matrix >= 0), "Unpaired metric support")
    means = matrix.mean(axis=0)
    if draws is not None:
        weights, inverse = draws
        clusters = np.zeros((weights.shape[1], len(labels), 2))
        np.add.at(clusters, inverse, matrix)
        sums = (weights @ clusters.reshape(len(clusters), -1)).reshape(BOOTSTRAPS, len(labels), 2)
        require(np.all(sums[..., 0] > 0), "A bootstrap draw had a zero denominator")
        relative = 100 * (sums[..., 0] - sums[..., 1]) / sums[..., 0]
        intervals = np.percentile(relative, [2.5, 97.5], axis=0)
    for i, (method, other, arm, metric) in enumerate(labels):
        baseline, corrected = means[i]
        require(baseline > 0, "Zero baseline")
        tables["effects"].append({
            "dataset": dataset, "scope": scope, "backbone": method, "comparator": other, "arm": arm,
            "metric": metric, "n": len(matrix), "baseline": baseline, "corrected": corrected,
            "absolute_gain": baseline - corrected, "percent_gain": 100 * (baseline - corrected) / baseline,
            "lower": intervals[0, i] if draws is not None else "",
            "upper": intervals[1, i] if draws is not None else "",
            "improved_sequences": int((matrix[:, i, 0] > matrix[:, i, 1]).sum()),
        })


def summarize(root: Path, target: Path):
    tables = defaultdict(list)
    manifests = []
    for dataset, folds, models in (("aist", range(5), AIST_MODELS), ("lafan", range(1, 5), TRANSFER_MODELS)):
        names, split_scores = [], defaultdict(list)
        for fold in folds:
            folder = root / dataset / f"fold{fold}"
            roster, values, evidence = split_results(folder, dataset, fold, models, tables)
            names.extend(roster)
            manifests.append(evidence)
            for key, score in values.items():
                split_scores[key].append(score)
        require(len(set(names)) == len(names) == (1363 if dataset == "aist" else 64), "Bad evaluation roster")
        scores = {key: np.concatenate(items, axis=1) for key, items in split_scores.items()}
        draws = cluster_draws(names) if dataset == "aist" else None
        for scope, conditions in SCOPES.items():
            grouped = {key: scope_scores(score, conditions) for key, score in scores.items()}
            for (method, arm), val in grouped.items():
                tables["scores"].append({"dataset": dataset, "backbone": method, "arm": arm, "scope": scope,
                                         "n": len(val), **numeric_means(val),
                                         **{name + "_n": int(np.isfinite(val[:, i]).sum())
                                            for i, name in enumerate(METRICS) if i >= 5}})
            if scope in GROUPS:
                paired_effects(dataset, scope, grouped, models, tables, draws)
    require(len(tables["fits"]) == 84 and len(tables["training"]) == 24, "Incomplete experiment")
    target.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in tables.items():
        path = target / f"boundary_{name}.csv"
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        files[path.name] = {"sha256": digest(path), "rows": len(rows)}
    write_json(target / "boundary_manifest.json", {
        "plan_sha256": PLAN_SHA, "aggregation_sha256": digest(Path(__file__)),
        "aist_cluster_bootstraps": BOOTSTRAPS, "aist_bootstrap_seed": BOOT_SEED,
        "subject5_accessed": False, "splits": manifests, "tables": files,
    }, exclusive=True)
    print(json.dumps(files, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    summarize(options.runs, options.output)
