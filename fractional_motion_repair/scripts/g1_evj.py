"""G1: paired post-hoc intervals from the approved C/D1b EVJ archives."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from itertools import product
from pathlib import Path
import sys

import numpy as np


MAIN_COMMIT = "95210bbdd362af85a5183916915307fb04949af3"
PLAN_MERGE = "466b3d95b96cff8c4e9c5ed4f5471f045556746d"
APPROVAL = "https://github.com/Casey-sketch-cyber/Multi-Band-Fractional-Memory/pull/49#issuecomment-7580194587"
PLAN = "docs/revision/analysis_plans/G1.md"
REVISION = "fractional_motion_repair/results/revision"
PINNED_SHA256 = {
    PLAN: "77dbc9819324cdb6c4452538f0e1de8d009e0994c2a17732c54403147b6f1baf",
    f"{REVISION}/main_table_manifest.json": "d48e8ff50765a8bcc272eab32b55e2a1d332f3bbf26c441ce79ead44779d30bc",
    f"{REVISION}/main_table_freeze_evidence.json": "319baa4ec4c6db078d40b4de1c0bb46abc6e285bd126ba03f84132969ebc7ac3",
    f"{REVISION}/main_table_reference_audit.json": "c635d49420da1319b454b464c4a1e45ba1587336d63fccc23de2870922444d1c",
    f"{REVISION}/kernel_test_manifest.json": "cedae980978f25c355a35cfd9f5673fea177bfd424f3024d8c5f3c0f2a6f00c7",
    f"{REVISION}/baseline_test_manifest.json": "7c4aba19e703859fe1a20aff1948e972297797d2b055b356beabf379ae717eeb",
    "fractional_motion_repair/src/kernel_inference.py": "f42c1bfd9f8c549fb129214a6fcfb33d94c7a0a34cb6e2856f35785c631e8d9e",
    "fractional_motion_repair/src/pilot.py": "22378642a45fea3cac67829cb5aba62d023bd6108e7b5195f2315053431e8e26",
}
SEEDS = (20261201, 20261202, 20261203)
CONDITIONS = (
    "limb24", "limb36", "limb48", "limb60", "limb72", "limb84", "limb96",
    "temporal32", "temporal48", "mixed",
)
MASK_SEEDS = {condition: 20271101 + c for c, condition in enumerate(CONDITIONS)}
ENDPOINTS = {
    "L": ("limb60", "limb72", "limb84", "limb96"),
    "W": ("temporal32", "temporal48"),
}
KERNELS = ("B0", *(f"B3_K{index}" for index in range(8)))
BASELINES = ("linear", "pchip", "hankel", "bigru", "transformer", "patch_transformer", "saits")
PROPOSED = "B3_K5"
COMPARATORS = ("B0", *BASELINES, *(method for method in KERNELS[1:] if method != PROPOSED))
METHODS = (PROPOSED, *COMPARATORS)
FOLD_SEEDS = set(product(range(5), SEEDS))
REPETITIONS = 10_000
BOOTSTRAP_SEED = 20261114
TABLE = "g1_evj_intervals_post_hoc.csv"
MANIFEST = "g1_evj_manifest_post_hoc.json"
EVJ = "endpoint_velocity_jump_error"
POINTS = "endpoint_velocity_jump_points"
SUPPORT_FIELDS = ("windows", "missing_points", POINTS)


class IntegrityError(ValueError):
    """A planned check failed with a message safe for aggregate run logs."""


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def choreography_group(name):
    """Same grouping as the pinned pilot.choreography_group."""
    genre = name.split("_", maxsplit=1)[0]
    match = re.search(r"_ch(\d+)", name)
    choreography = f"ch{match.group(1)}" if match else name
    return genre, f"{genre}_{choreography}"


def stage_sources(pinned, kernel_dir, baseline_dir):
    """Authenticate the plan, frozen recordings and result manifests before reading sequence CSVs."""
    for relative, expected in PINNED_SHA256.items():
        require(digest(pinned / relative) == expected, f"Unapproved pinned input: {relative}")
    metadata = pinned / REVISION
    main = read_json(metadata / "main_table_manifest.json")
    public_freeze = read_json(metadata / "main_table_freeze_evidence.json")
    reference = read_json(metadata / "main_table_reference_audit.json")
    paired_folds = public_freeze["reference_agreement"]["folds"]
    require(
        public_freeze["reference_agreement"]["passed"] is True
        and public_freeze["reference_agreement"]["sha256"] == PINNED_SHA256[f"{REVISION}/main_table_reference_audit.json"]
        and reference["folds"] == paired_folds
        and main["baseline_freeze_sha256"] == public_freeze["freeze_sha256"]
        and main["kernel_freeze_sha256"] == public_freeze["reference_kernel_freeze_sha256"]
        and main["baseline_test_approval_sha256"] == public_freeze["approval"]["sha256"],
        "Pinned D1b provenance receipts disagree",
    )
    files = {
        "kernel": (
            kernel_dir / "test_freeze.json",
            kernel_dir / "summary/kernel_test_manifest.json",
            kernel_dir / "summary/kernel_sequence_results.csv",
            "revision_frozen_kernel_test", KERNELS,
        ),
        "baseline": (
            baseline_dir / "test/test_freeze.json",
            baseline_dir / "summary/baseline_test_manifest.json",
            baseline_dir / "summary/baseline_sequence_results.csv",
            "revision_frozen_baseline_test", BASELINES,
        ),
    }
    archives = {}
    for name, (frozen, manifest, sequence, stage, methods) in files.items():
        freeze_hash = digest(frozen)
        manifest_hash = digest(manifest)
        require(
            freeze_hash == main[f"{name}_freeze_sha256"]
            and manifest_hash == main["input_sha256"][manifest.name]
            and manifest_hash == PINNED_SHA256[f"{REVISION}/{manifest.name}"],
            f"{name} freeze or test manifest differs from approved D1b provenance",
        )
        receipt, freeze = read_json(manifest), read_json(frozen)
        require(
            receipt["freeze_sha256"] == freeze_hash
            and receipt["stage"] == freeze["stage"] == stage
            and receipt["test_set_accessed"] is True
            and freeze["test_set_accessed"] is False
            and freeze["models_frozen"] is True
            and freeze["mask_seeds"] == MASK_SEEDS
            and tuple(freeze["training_seeds"]) == SEEDS
            and (freeze["frames"], freeze["stride"], freeze["batch_size"], freeze["num_workers"]) == (128, 128, 32, 0)
            and freeze["proposed_method"] == PROPOSED
            and receipt["rows"] == len(methods) * len(FOLD_SEEDS) * len(CONDITIONS)
            and receipt["sequence_result_sha256"] == main["input_sha256"][sequence.name],
            f"{name} archive does not meet the planned stage, settings, or receipt",
        )
        archives[name] = {
            "freeze": freeze, "receipt": receipt, "sequence": sequence, "methods": methods,
            "freeze_sha256": freeze_hash, "manifest_sha256": manifest_hash,
            "sequence_sha256": receipt["sequence_result_sha256"],
        }
    baseline = archives["baseline"]
    require(
        baseline["freeze"]["approval"] == public_freeze["approval"]
        and baseline["freeze"]["reference_kernel_freeze"]["sha256"] == archives["kernel"]["freeze_sha256"]
        and baseline["receipt"]["reference_kernel_freeze_sha256"] == archives["kernel"]["freeze_sha256"],
        "D1b archive cites a different comparison freeze",
    )
    return archives, paired_folds


def frozen_roster(archives, fold_evidence):
    run_maps = {}
    for name, archive in archives.items():
        runs = archive["freeze"]["runs"]
        run_map = {(run["fold"], run["seed"]): run for run in runs}
        require(len(runs) == len(FOLD_SEEDS) and set(run_map) == FOLD_SEEDS,
                f"Invalid {name} frozen fold and seed grid")
        run_maps[name] = run_map
    roster, all_indices, group_folds = {}, set(), {}
    require(set(fold_evidence) == {str(fold) for fold in range(5)}, "Invalid public fold audit")
    for fold in range(5):
        frozen = run_maps["kernel"][fold, SEEDS[0]]
        expected = fold_evidence[str(fold)]
        names, indices = frozen["eligible_test_sequences"], frozen["eligible_test_indices"]
        require(
            len(names) == len(indices) == expected["sequences"] and len(names) > 0
            and len(names) == len(set(names)) and len(indices) == len(set(indices))
            and record_digest(names) == expected["test_sequence_order_sha256"]
            and record_digest(indices) == expected["test_indices_sha256"]
            and record_digest(frozen["split"]) == expected["split_sha256"],
            f"Fold {fold} does not match the frozen public split and order",
        )
        for name, run_map in run_maps.items():
            for seed in SEEDS:
                actual = run_map[fold, seed]
                require(
                    actual["eligible_test_sequences"] == names and actual["eligible_test_indices"] == indices
                    and actual["split"] == frozen["split"]
                    and set(actual["methods"]) == set(archives[name]["methods"]),
                    f"{name} differs from C frozen pair {fold}/{seed}",
                )
        for sequence, index in zip(names, indices, strict=True):
            require(
                bool(sequence) and index >= 0 and sequence not in roster and index not in all_indices
                and group_folds.setdefault(choreography_group(sequence), fold) == fold,
                f"Duplicate sequence, index, or cross-fold group in fold {fold}",
            )
            roster[sequence] = (fold, index)
            all_indices.add(index)
    return roster, run_maps


def parse_count(value):
    number = float(value)
    require(number.is_integer() and number >= 0, "Invalid support count")
    return int(number)


def parse_evj(value, points):
    if points == 0:
        require(value == "", "EVJ exists despite zero support")
        return np.nan
    require(value != "", "EVJ missing despite positive support")
    metric = float(value)
    require(math.isfinite(metric) and metric >= 0, "Invalid nonfinite or negative EVJ")
    return metric


def read_archive(archive, names, roster, values, seen, support):
    path, methods = archive["sequence"], archive["methods"]
    require(digest(path) == archive["sequence_sha256"], f"Archived digest mismatch: {path.name}")
    name_positions = {name: offset for offset, name in enumerate(names)}
    required = {"fold", "seed", "method", "condition", "mask_seed", "sequence", "sequence_index", EVJ, *SUPPORT_FIELDS}
    count = 0
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        require(len(header) == len(set(header)) and required <= set(header), f"Invalid EVJ columns: {path.name}")
        for line, row in enumerate(reader, start=2):
            try:
                require(None not in row and all(row[field] is not None for field in required), "Malformed CSV row")
                method, condition, sequence = row["method"], row["condition"], row["sequence"]
                require(method in methods and condition in MASK_SEEDS and sequence in roster, "Unexpected sequence cell")
                fold, index = roster[sequence]
                require(
                    int(row["fold"]) == fold and parse_count(row["sequence_index"]) == index
                    and int(row["mask_seed"]) == MASK_SEEDS[condition],
                    "Fold, sequence index or mask seed differs from freeze",
                )
                s, c, n = SEEDS.index(int(row["seed"])), CONDITIONS.index(condition), name_positions[sequence]
                m = METHODS.index(method)
                require(not seen[m, c, s, n], "Duplicate sequence cell")
                windows, missing, points = (parse_count(row[field]) for field in SUPPORT_FIELDS)
                require(windows > 0 and missing > 0, "Invalid window or missing-point support")
                counts = (windows, missing, points)
                if support[c, n, 0] == 0:
                    support[c, n] = counts
                require(tuple(support[c, n]) == counts, "Cross-method or cross-seed support mismatch")
                values[m, c, s, n] = parse_evj(row[EVJ], points)
                seen[m, c, s, n] = True
                count += 1
            except (ValueError, OverflowError) as exc:
                reason = str(exc) if isinstance(exc, IntegrityError) else "Malformed numeric field"
                raise IntegrityError(f"{path.name} line {line}: {reason}") from None
    require(count == archive["receipt"]["sequence_rows"] == len(methods) * len(CONDITIONS) * len(SEEDS) * len(names),
            f"Archive sequence count mismatch: {path.name}")
    require(digest(path) == archive["sequence_sha256"], f"Archive changed while reading: {path.name}")
    return count


def draw_counts(groups, repetitions=REPETITIONS, seed=BOOTSTRAP_SEED):
    """Match the sorting and RNG in the pinned kernel_inference.cluster_draw_counts."""
    unique = sorted(set(groups))
    require(len(unique) >= 2, "Cluster interval needs at least two groups")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(unique), size=(repetitions, len(unique)))
    counts = np.zeros((repetitions, len(unique)), dtype=np.int64)
    np.add.at(counts, (np.arange(repetitions)[:, None], indices), 1)
    return unique, counts


def build_rows(values, points, groups):
    """Apply a common complete-case mask and bootstrap sequence-weighted paired differences."""
    rows, draw_cache = [], {}
    scopes = {condition: (condition,) for condition in CONDITIONS} | ENDPOINTS
    for scope, members in scopes.items():
        indices = [CONDITIONS.index(condition) for condition in members]
        eligible = np.all(points[indices] > 0, axis=0)
        paired_groups = [group for group, include in zip(groups, eligible, strict=True) if include]
        sequences, clusters = int(eligible.sum()), len(set(paired_groups))
        status = "ok" if clusters >= 2 else ("single_group" if clusters else "no_support")
        means = differences = low = high = [None] * len(METHODS)
        if sequences:
            selected = values[:, indices, :, :][..., eligible].mean(axis=2).mean(axis=1)
            require(np.isfinite(selected).all(), "Selected EVJ contains a missing value")
            means = selected.mean(axis=1).tolist()
            paired = selected - selected[0]
            differences = paired.mean(axis=1).tolist()
            if clusters >= 2:
                key = eligible.tobytes()
                if key not in draw_cache:
                    unique, draws = draw_counts(paired_groups)
                    positions = {group: i for i, group in enumerate(unique)}
                    group_index = np.asarray([positions[group] for group in paired_groups])
                    denominator = draws @ np.bincount(group_index, minlength=clusters)
                    draw_cache[key] = (draws, group_index, denominator)
                draws, group_index, denominator = draw_cache[key]
                sums = np.zeros((clusters, len(METHODS)), dtype=np.float64)
                np.add.at(sums, group_index, paired.T)
                samples = (draws @ sums) / denominator[:, None]
                low, high = np.quantile(samples, (0.025, 0.975), axis=0).tolist()
        for method in COMPARATORS:
            m = METHODS.index(method)
            rows.append({
                "analysis_role": "post_hoc", "reference_method": PROPOSED, "comparator_method": method,
                "comparison_family": "main_table" if method in ("B0", *BASELINES) else "same_backbone_ablation",
                "scope": scope, "frozen_sequences": len(groups), "paired_sequences": sequences,
                "zero_support_excluded_sequences": len(groups) - sequences, "paired_choreography_groups": clusters,
                "reference_evj": means[0], "comparator_evj": means[m], "comparator_minus_reference_evj": differences[m],
                "descriptive_ci95_low": low[m], "descriptive_ci95_high": high[m], "status": status,
            })
    require(len(rows) == 180, "G1 result grid must have 180 comparison rows")
    return rows, len(draw_cache)


def provenance(archive, runs):
    freeze = archive["freeze"]
    return {
        "test_manifest_sha256": archive["manifest_sha256"], "freeze_sha256": archive["freeze_sha256"],
        "sequence_results_sha256": archive["sequence_sha256"],
        "stored_test_set_accessed": archive["receipt"]["test_set_accessed"],
        "evaluation_source_sha256": freeze.get("evaluation_source_sha256", freeze.get("source_sha256")),
        "evaluation_runtime_by_run": archive["receipt"]["runtime_by_run"],
        "checkpoint_sha256_by_run": [
            {
                "fold": fold, "seed": seed,
                "method_sha256": {
                    method: record["checkpoint"]["sha256"] if record["checkpoint"] is not None else None
                    for method, record in runs[fold, seed]["methods"].items()
                },
                **({"short_checkpoint_sha256": runs[fold, seed]["short_checkpoint"]["sha256"]}
                   if "short_checkpoint" in runs[fold, seed] else {}),
            }
            for fold, seed in sorted(runs)
        ],
    }


def analyze(pinned, kernel_dir, baseline_dir, out_dir):
    require(not out_dir.exists(), "Output directory already exists; preserve the original execution")
    archives, fold_evidence = stage_sources(pinned, kernel_dir, baseline_dir)
    roster, runs = frozen_roster(archives, fold_evidence)
    inputs = {name: provenance(archive, runs[name]) for name, archive in archives.items()}
    # Both selection manifests are approved before any sequence CSV is opened.
    for archive in archives.values():
        require(digest(archive["sequence"]) == archive["sequence_sha256"],
                f"Archived digest mismatch: {archive['sequence'].name}")
    names = sorted(roster)
    groups = [choreography_group(name) for name in names]
    shape = (len(METHODS), len(CONDITIONS), len(SEEDS), len(names))
    values, seen = np.full(shape, np.nan), np.zeros(shape, dtype=np.bool_)
    support = np.zeros((len(CONDITIONS), len(names), len(SUPPORT_FIELDS)), dtype=np.int64)
    archive_counts = {
        name: read_archive(archive, names, roster, values, seen, support) for name, archive in archives.items()
    }
    require(seen.all(), "Incomplete cross-archive sequence grid")
    require(np.all(support[..., 0] == support[0, :, 0]), "Window counts differ by condition")
    for fold in range(5):
        in_fold = np.asarray([roster[name][0] == fold for name in names])
        require(
            int(in_fold.sum()) == fold_evidence[str(fold)]["sequences"]
            and np.all(support[:, in_fold, 0].sum(axis=1) == fold_evidence[str(fold)]["windows"]),
            f"Archived fold {fold} window/sequence coverage differs from the approved geometry",
        )
    rows, draw_sets = build_rows(values, support[..., 2], groups)
    out_dir.mkdir(parents=True, exist_ok=False)
    with (out_dir / TABLE).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    value = {
        "stage": "G1_endpoint_velocity_jump", "analysis_role": "post_hoc",
        "plan": PLAN, "plan_merge_commit": PLAN_MERGE, "approval": APPROVAL,
        "execution_base_main_commit": MAIN_COMMIT, "analysis_source_sha256": digest(Path(__file__)),
        "pinned_provenance_sha256": PINNED_SHA256, "inputs": inputs, "folds": fold_evidence,
        "test_set_accessed": False, "stored_test_sequence_results_read": True,
        "test_predictions_recomputed": 0, "training_runs": 0,
        "validated_archive_rows": archive_counts, "windows_stride_frames": 128, "window_frames": 128,
        "training_seeds": SEEDS, "mask_seeds": MASK_SEEDS, "endpoints": ENDPOINTS,
        "evj_field": EVJ, "support_field": POINTS, "estimate": "Comparator - ECB-TGL, equal paired-sequence weights",
        "support_validation": "Complete frozen grid; index, window, mask and point support matched across seeds and methods",
        "endpoint_eligibility": "Positive mask-support points for every constituent condition; shared across methods",
        "bootstrap": {
            "repetitions": REPETITIONS, "seed": BOOTSTRAP_SEED, "unique_eligible_draw_sets": draw_sets,
            "unit": "Genre/choreography clusters, sampled with replacement",
            "interval": "Descriptive 2.5th and 97.5th sample percentiles",
        },
        "numpy_version": np.__version__, "python_version": sys.version.split()[0], "analysis_device": "cpu",
        "rows": len(rows), "table_sha256": digest(out_dir / TABLE),
    }
    with (out_dir / MANIFEST).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    print(json.dumps({"rows": len(rows), "validated_archive_rows": archive_counts, "table_sha256": value["table_sha256"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("pinned", "kernel-dir", "baseline-dir", "out-dir"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    analyze(args.pinned, args.kernel_dir, args.baseline_dir, args.out_dir)


if __name__ == "__main__":
    main()
