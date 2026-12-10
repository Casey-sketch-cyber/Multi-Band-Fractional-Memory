"""G2a approved mask-only P3 geometry statistics, computed on CPU."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform

import numpy as np
import torch
from torch.nn import functional as F

from pilot import choreography_group, make_mask


APPROVAL = "https://github.com/Casey-sketch-cyber/Multi-Band-Fractional-Memory/pull/51#issuecomment-7580194921"
PLAN_COMMIT = "95210bbdd362af85a5183916915307fb04949af3"
FREEZE_SHA256 = "bfae4b572501c6fd588993c6069ffa292db03bd40c51138afe6a06057972a010"
LABEL = "post_hoc"
FRAMES, STRIDE, JOINTS, BATCH = 128, 128, 17, 32
WIDTHS = (9, 33, 97)
SEEDS = (20261201, 20261202, 20261203)
CONDITIONS = (
    "limb24", "limb36", "limb48", "limb60", "limb72", "limb84", "limb96",
    "temporal32", "temporal48", "mixed",
)
MASK_SEEDS = {name: 20271101 + i for i, name in enumerate(CONDITIONS)}
ENDPOINTS = {
    **{name: (name,) for name in CONDITIONS},
    "L": ("limb60", "limb72", "limb84", "limb96"),
    "W": ("temporal32", "temporal48"),
}
BOOTSTRAP_REPETITIONS, BOOTSTRAP_SEED = 10000, 20261114
METRICS = (
    ("blind_w9", "bounded_frames"),
    ("blind_w33", "bounded_frames"),
    ("blind_w97", "bounded_frames"),
    ("constant_w97", "bounded_frames"),
    ("legacy_full_support_w97", "bounded_frames"),
    ("zero_space_frames_w97", "bounded_frames"),
    ("zero_space_frames_nonempty_w97", "bounded_frames"),
    ("zero_space_frames_empty_w97", "bounded_frames"),
    ("zero_space_gaps_w97", "bounded_gaps"),
    ("zero_space_gaps_nonempty_w97", "bounded_gaps"),
    ("zero_space_gaps_empty_w97", "bounded_gaps"),
)
COUNTS = (
    "windows", "eligible_windows", "missing_frames",
    "bounded_frames", "single_endpoint_frames", "no_endpoint_frames",
    "bounded_gaps", "single_endpoint_gaps", "no_endpoint_gaps",
    *(name for name, _ in METRICS),
)
COUNT_INDEX = {name: i for i, name in enumerate(COUNTS)}
CONDITION_INDEX = {name: i for i, name in enumerate(CONDITIONS)}
CONTRASTS = (("blind_w9", "blind_w33"), ("blind_w33", "blind_w97"), ("blind_w9", "blind_w97"))
SCOPE = {
    "test_set_accessed": True,
    "test_set_access_scope": "frozen test-window indices and protocol visibility masks only",
    "test_motion_accessed": False,
    "predictions_accessed": False,
    "checkpoints_used": False,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_bytes(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, f"SHA-256 mismatch for {path.name}")
    return data


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def write_csv(path, rows):
    require(len(rows) > 0, f"No output rows for {path.name}")
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prefix(values):
    totals = np.cumsum(values, axis=-1, dtype=np.int64)
    return np.pad(totals, [(0, 0)] * (totals.ndim - 1) + [(1, 0)])


def geometry(mask):
    """Compute integer numerators and denominators per window from [B,T,J]."""
    require(mask.ndim == 3 and mask.shape[1] == FRAMES, "Invalid mask shape")
    require(np.all((mask == 0) | (mask == 1)), "Nonbinary mask")
    observed = mask.transpose(0, 2, 1).astype(bool)
    missing = ~observed
    increment = np.zeros_like(observed)
    increment[..., 1:] = observed[..., 1:] & observed[..., :-1]
    frames = np.arange(FRAMES)
    bp = observed.shape[0]
    counts = np.zeros((bp, len(COUNTS)), dtype=np.int64)
    counts[:, COUNT_INDEX["windows"]] = 1
    counts[:, COUNT_INDEX["missing_frames"]] = missing.sum(axis=(1, 2))
    hidden_start = missing & np.concatenate((np.ones_like(missing[..., :1]), observed[..., :-1]), axis=-1)
    hidden_end = missing & np.concatenate((observed[..., 1:], np.ones_like(missing[..., :1])), axis=-1)
    window, joint, start = np.nonzero(hidden_start)
    end_window, end_joint, last = np.nonzero(hidden_end)
    require(np.array_equal(window, end_window) and np.array_equal(joint, end_joint), "Gap boundary pairing")
    stop = last + 1
    gap_size = stop - start
    require(bool((gap_size > 0).all()), "Nonpositive gap length")
    gap_type = (start > 0).astype(np.int8) + (stop < FRAMES)
    for label, code in (("bounded", 2), ("single_endpoint", 1), ("no_endpoint", 0)):
        selected = gap_type == code
        np.add.at(counts[:, COUNT_INDEX[f"{label}_gaps"]], window[selected], 1)
        np.add.at(counts[:, COUNT_INDEX[f"{label}_frames"]], window[selected], gap_size[selected])
    require(np.array_equal(
        counts[:, COUNT_INDEX["missing_frames"]],
        counts[:, [COUNT_INDEX[f"{name}_frames"] for name in ("bounded", "single_endpoint", "no_endpoint")]].sum(axis=1),
    ), "Gap boundary frame count conservation")
    require(sum(counts[:, COUNT_INDEX[f"{name}_gaps"]].sum() for name in ("bounded", "single_endpoint", "no_endpoint")) == len(window),
            "Gap boundary count conservation")
    bounded = missing & np.logical_or.accumulate(observed, axis=-1) & np.logical_or.accumulate(observed[..., ::-1], axis=-1)[..., ::-1]
    require(np.array_equal(bounded.sum(axis=(1, 2)), counts[:, COUNT_INDEX["bounded_frames"]]), "Bounded frame cross-check")
    counts[:, COUNT_INDEX["eligible_windows"]] = counts[:, COUNT_INDEX["bounded_frames"]] > 0

    bounded_gap = gap_type == 2
    bw, bj, begin, right = window[bounded_gap], joint[bounded_gap], start[bounded_gap], stop[bounded_gap]
    lengths = right - begin
    primitive = (begin >= 2) & (right + 1 < FRAMES)
    paired_windows, paired_joints = bw[primitive], bj[primitive]
    known_formula = primitive.copy()
    known_formula[primitive] = (
        increment[paired_windows, paired_joints, begin[primitive] - 1]
        & increment[paired_windows, paired_joints, right[primitive] + 1]
    )
    support_prefix = prefix(increment)
    pool_input = torch.from_numpy(increment.copy()).reshape(-1, 1, FRAMES).to(torch.float32)
    for width in WIDTHS:
        # [lo, hi) denotes the exact slice of sorted visible-increment indices.
        lo = support_prefix[..., np.maximum(0, frames - width + 1)]
        hi = support_prefix[..., np.minimum(FRAMES, frames + width)]
        supported = hi > lo
        pooled = F.max_pool1d(pool_input, 2 * width - 1, stride=1, padding=width - 1)
        require(np.array_equal(supported, pooled.numpy().reshape(observed.shape).astype(bool)),
                f"Explicit support differs from T0.3 pooling (width {width})")
        blind = bounded & ~supported
        counts[:, COUNT_INDEX[f"blind_w{width}"]] = blind.sum(axis=(1, 2))
        blind_prefix = prefix(blind)
        measured = blind_prefix[bw, bj, right] - blind_prefix[bw, bj, begin]
        expected = np.maximum(0, lengths + 3 - 2 * width)
        require(np.array_equal(measured[known_formula], expected[known_formula]),
                f"P3 closed form differs (width {width})")

    blind_counts = counts[:, [COUNT_INDEX[f"blind_w{width}"] for width in WIDTHS]]
    require(bool(np.all(np.diff(blind_counts, axis=1) <= 0)), "Blind counts are not monotone")
    # lo, hi and supported now refer to width 97. All empty sets are equal even
    # when the empty slices of the global support have differing offsets.
    adjacent_nonempty_equal = (
        supported[..., :-1] & supported[..., 1:]
        & (lo[..., :-1] == lo[..., 1:]) & (hi[..., :-1] == hi[..., 1:])
    )
    adjacent_equal = adjacent_nonempty_equal | (~supported[..., :-1] & ~supported[..., 1:])
    plateau = np.zeros_like(bounded)
    plateau[..., :-1] = adjacent_nonempty_equal
    plateau[..., 1:] |= adjacent_nonempty_equal & missing[..., :-1]
    counts[:, COUNT_INDEX["constant_w97"]] = (bounded & plateau).sum(axis=(1, 2))
    counts[:, COUNT_INDEX["legacy_full_support_w97"]] = (
        bounded & supported & (frames >= 31) & (frames <= 97)
    ).sum(axis=(1, 2))
    mismatch_prefix = prefix(~adjacent_equal)
    unchanged = mismatch_prefix[bw, bj, right] == mismatch_prefix[bw, bj, begin]
    nonempty = supported[bw, bj, begin]
    for suffix, selected in (("", unchanged), ("_nonempty", unchanged & nonempty), ("_empty", unchanged & ~nonempty)):
        np.add.at(counts[:, COUNT_INDEX[f"zero_space_gaps{suffix}_w97"]], bw[selected], 1)
        np.add.at(counts[:, COUNT_INDEX[f"zero_space_frames{suffix}_w97"]], bw[selected], lengths[selected])
    for unit in ("gaps", "frames"):
        require(np.array_equal(
            counts[:, COUNT_INDEX[f"zero_space_{unit}_w97"]],
            counts[:, COUNT_INDEX[f"zero_space_{unit}_nonempty_w97"]] + counts[:, COUNT_INDEX[f"zero_space_{unit}_empty_w97"]],
        ), f"P3 {unit} subtype count conservation")
    for metric, denominator in METRICS:
        require(bool(np.all(counts[:, COUNT_INDEX[metric]] <= counts[:, COUNT_INDEX[denominator]])),
                f"Numerator exceeds denominator for {metric}")
    return counts


def synthetic_checks():
    masks = np.ones((7, FRAMES, 1), dtype=np.uint8)
    masks[0, 30:102, 0] = 0
    masks[1, [0, 2, 3, 6, 7, 10, 43, 44, 118, 126, 127], 0] = 0
    masks[2, :, 0] = 0
    masks[3, :, 0] = 0
    masks[3, [10, 100], 0] = 1
    masks[4, 40:50, 0] = 0
    masks[5, 95:98, 0] = 0
    masks[6, 1:25, 0] = 0
    actual = [dict(zip(COUNTS, row, strict=True)) for row in geometry(masks)]

    def explicit(mask):
        visible = {t for t in range(1, FRAMES) if mask[t] and mask[t - 1]}
        missing = [t for t in range(FRAMES) if not mask[t]]
        starts = [t for t in missing if t == 0 or mask[t - 1]]
        stops = [t + 1 for t in missing if t == FRAMES - 1 or mask[t + 1]]
        counts = dict.fromkeys(COUNTS, 0)
        counts.update(windows=1, missing_frames=len(missing))
        for start, stop in zip(starts, stops, strict=True):
            gap = range(start, stop)
            label = "bounded" if 0 < start and stop < FRAMES else (
                "no_endpoint" if start == 0 and stop == FRAMES else "single_endpoint"
            )
            counts[f"{label}_gaps"] += 1
            counts[f"{label}_frames"] += len(gap)
            if label != "bounded":
                continue
            counts["eligible_windows"] = 1
            support = {}
            for width in WIDTHS:
                support = {t: {s for s in visible if abs(s - t) < width} for t in range(start, stop + 1)}
                counts[f"blind_w{width}"] += sum(not support[t] for t in gap)
            for t in gap:
                neighbors = [j for j in (t - 1, t + 1) if start <= j <= stop]
                counts["constant_w97"] += bool(support[t]) and any(support[j] == support[t] for j in neighbors)
                counts["legacy_full_support_w97"] += bool(support[t]) and 31 <= t <= 97
            if all(support[t] == support[start] for t in range(start, stop + 1)):
                kind = "nonempty" if support[start] else "empty"
                counts["zero_space_frames_w97"] += len(gap)
                counts[f"zero_space_frames_{kind}_w97"] += len(gap)
                counts["zero_space_gaps_w97"] += 1
                counts[f"zero_space_gaps_{kind}_w97"] += 1
        return counts

    for index, mask in enumerate(masks[:, :, 0]):
        require(actual[index] == explicit(mask), f"Mask set-enumeration check failed for synthetic case {index}")
    require(actual[0]["blind_w9"] == 72 + 3 - 18 and actual[0]["blind_w33"] == 72 + 3 - 66,
            "Synthetic adjacent-endpoint closed form")
    require(actual[1]["bounded_gaps"] > 1 and actual[1]["single_endpoint_gaps"] == 2, "Synthetic multiple and edge gaps")
    require(actual[2]["no_endpoint_frames"] == FRAMES and actual[2]["bounded_frames"] == 0, "Synthetic no endpoint")
    require(actual[3]["zero_space_frames_empty_w97"] == 89, "Synthetic all-blind fallback")
    require(actual[4]["constant_w97"] == actual[4]["zero_space_frames_nonempty_w97"] == 10, "Synthetic constant gap")
    require(actual[5]["constant_w97"] == 3 and actual[5]["zero_space_frames_w97"] == 0, "Synthetic right endpoint changes support")
    require(actual[6]["bounded_frames"] == 24 and actual[6]["blind_w9"] > 0, "Synthetic bounded at window edge")
    # Axis order and multiple joint channels also matter in the production batch.
    require(np.array_equal(geometry(masks.transpose(2, 1, 0))[0], geometry(masks).sum(axis=0) - np.array(
        [6, sum(row["eligible_windows"] for row in actual) - 1, *([0] * (len(COUNTS) - 2))]
    )), "Synthetic multi-joint mask does not match pooled individual channels")
    return [
        "adjacent-endpoint P3 formula", "mixed multiple gaps", "window boundaries", "no endpoint",
        "all-blind fallback", "nonempty constant support", "right-endpoint distinguishing local and whole-gap",
        "independent explicit-set reference", "T0.3 max-pool agreement", "multi-joint orientation",
    ]


def check_frozen_inputs(args):
    require(args.approved_commit == PLAN_COMMIT, "Unapproved source commit")
    approved_plan = args.snapshot / "docs/revision/analysis_plans/G2a.md"
    require(digest(approved_plan.read_bytes()) == args.plan_sha256, "Approved plan bytes differ")
    frozen = json.loads(checked_bytes(args.freeze, FREEZE_SHA256))
    require(frozen["stage"] == "revision_frozen_kernel_test" and frozen["models_frozen"] is True
            and frozen["test_set_accessed"] is False, "Unexpected freeze stage")
    require(tuple(frozen[field] for field in ("frames", "stride", "batch_size", "num_workers")) == (FRAMES, STRIDE, BATCH, 0),
            "Frozen test window settings differ")
    require(list(frozen["mask_seeds"].items()) == list(MASK_SEEDS.items()), "Frozen mask seed order differs")
    require(tuple(frozen["training_seeds"]) == SEEDS, "Frozen training-seed coverage differs")
    require(sorted((run["fold"], run["seed"]) for run in frozen["runs"]) == [(fold, seed) for fold in range(5) for seed in SEEDS],
            "Frozen fold/seed coverage differs")
    src = args.snapshot / "fractional_motion_repair/src"
    require(Path(make_mask.__code__.co_filename).resolve() == (src / "pilot.py").resolve(), "Wrong pilot import")
    source_hashes = {name: digest((src / name).read_bytes()) for name in ("pilot.py", "raw_suite.py", "stage0_validation.py")}
    require(source_hashes["pilot.py"] == frozen["evaluation_source_sha256"]["pilot.py"], "Frozen pilot source differs")
    require(source_hashes["raw_suite.py"] == frozen["evaluation_source_sha256"]["raw_suite.py"], "Frozen fixed-window source differs")
    source_hashes[Path(__file__).name] = digest(Path(__file__).read_bytes())
    protocol = args.snapshot / "fractional_motion_repair/protocols/mathematics_revision_protocol.md"
    checked_bytes(protocol, frozen["protocol"]["sha256"])
    split_hashes, folds = {}, []
    for fold in range(5):
        split_path = args.snapshot / "fractional_motion_repair/results/revision/splits/primary" / f"fold{fold}.json"
        split_bytes = split_path.read_bytes()
        split_hashes[split_path.name] = digest(split_bytes)
        split = json.loads(split_bytes)
        require(split["fold"] == fold and split["fold_count"] == 5 and split["include_ignored"] is False,
                "Expected the frozen primary fold")
        runs = [run for run in frozen["runs"] if run["fold"] == fold]
        require(all(run["split"] == split for run in runs), "Frozen fold manifest differs")
        stable_fields = ("eligible_test_indices", "eligible_test_sequences", "excluded_short_test_sequences")
        for field in stable_fields:
            require(all(run[field] == runs[0][field] for run in runs), f"Fold invariant {field} differs across seeds")
        folds.append({field: runs[0][field] for field in stable_fields} | {"test": split["sequences"]["test"]})
    require(args.metadata.resolve(strict=True) == Path(frozen["metadata"]["path"]).resolve(strict=True)
            and args.metadata.name == "metadata.npz", "Metadata path differs from the freeze")
    meta_bytes = checked_bytes(args.metadata, frozen["metadata"]["sha256"])
    with np.load(io.BytesIO(meta_bytes), allow_pickle=False) as contents:
        names = contents["names"].astype(str)
        lengths = contents["lengths"]
    require(names.ndim == 1 and lengths.shape == names.shape and np.issubdtype(lengths.dtype, np.integer)
            and bool(np.all(lengths > 0)) and len(set(names)) == len(names), "Invalid frozen sequence metadata")
    seen_names, seen_groups, window_records, test_names = set(), {}, [], []
    for fold, record in enumerate(folds):
        ordered_names = record["test"]
        require(not seen_names.intersection(ordered_names) and len(set(ordered_names)) == len(ordered_names),
                "Test-fold sequence overlap")
        seen_names.update(ordered_names)
        for name in ordered_names:
            key = choreography_group(name)
            require(seen_groups.setdefault(key, fold) == fold, "Choreography group crosses test folds")
        indices = record["eligible_test_indices"]
        require(indices == sorted(set(indices)) and all(0 <= index < len(names) for index in indices),
                "Frozen sequence index order is invalid")
        eligible = names[indices].tolist()
        require(eligible == record["eligible_test_sequences"], "Frozen index does not match the sequence name")
        require(set(eligible) | set(record["excluded_short_test_sequences"]) == set(ordered_names)
                and not set(eligible) & set(record["excluded_short_test_sequences"]), "Unexpected short-sequence exclusion")
        name_to_index = {name: index for index, name in enumerate(names)}
        require(eligible == [name for name in ordered_names if lengths[name_to_index[name]] >= FRAMES]
                and record["excluded_short_test_sequences"] == [
                    name for name in ordered_names if lengths[name_to_index[name]] < FRAMES
                ], "Eligible windows differ from primary test sequence order")
        records = []
        for name, index in zip(eligible, indices, strict=True):
            last = int(lengths[index]) - FRAMES
            starts = list(range(0, last + 1, STRIDE))
            if starts[-1] != last:
                starts.append(last)
            require(len(starts) == len(set(starts)) and starts[-1] == last, "Invalid fixed window starts")
            records.extend((len(test_names), start) for start in starts)
            test_names.append(name)
        window_records.append(np.asarray(records, dtype=np.int64))
    require(all(len(records) > 0 for records in window_records), "Empty frozen test fold")
    return window_records, test_names, {
        "protocol_sha256": frozen["protocol"]["sha256"],
        "frozen_test_freeze_sha256": FREEZE_SHA256,
        "frozen_metadata_sha256": frozen["metadata"]["sha256"],
        "approved_plan_sha256": args.plan_sha256,
        "primary_fold_sha256": split_hashes,
        "source_sha256": source_hashes,
        "excluded_short_sequences_count": len(seen_names) - len(test_names),
    }


def run_mask_streams(arguments, records, names):
    sequence_counts = np.zeros((len(names), len(CONDITIONS), len(COUNTS)), dtype=np.int64)
    sequence_sum_ratios = np.zeros((len(names), len(CONDITIONS), len(METRICS)), dtype=np.float64)
    streams = []
    for fold, windows in enumerate(records):
        for condition, seed in MASK_SEEDS.items():
            ci = CONDITION_INDEX[condition]
            generator = torch.Generator(device="cpu").manual_seed(seed)
            checksum = hashlib.sha256()
            for begin in range(0, len(windows), BATCH):
                batch_windows = windows[begin:begin + BATCH]
                batch_mask = make_mask(len(batch_windows), FRAMES, JOINTS, condition, generator)
                require(batch_mask.device.type == "cpu" and tuple(batch_mask.shape) == (len(batch_windows), FRAMES, JOINTS, 1),
                        "Frozen mask generation shape or device differs")
                mask = batch_mask.numpy()[..., 0]
                require(np.all((mask == 0) | (mask == 1)), "Nonbinary protocol mask")
                checksum.update(np.asarray(mask, dtype=np.uint8, order="C").tobytes())
                per_window = geometry(mask)
                seqs = batch_windows[:, 0]
                np.add.at(sequence_counts[:, ci], seqs, per_window)
                for mi, (metric, denominator) in enumerate(METRICS):
                    num, den = per_window[:, COUNT_INDEX[metric]], per_window[:, COUNT_INDEX[denominator]]
                    ratios = np.divide(num, den, out=np.zeros_like(den, dtype=np.float64), where=den > 0)
                    require(np.array_equal(den > 0, per_window[:, COUNT_INDEX["eligible_windows"]] > 0),
                            "Frame and gap windows have different denominators")
                    np.add.at(sequence_sum_ratios[:, ci, mi], seqs, ratios)
            unique, expected_counts = np.unique(windows[:, 0], return_counts=True)
            require(np.array_equal(sequence_counts[unique, ci, COUNT_INDEX["windows"]], expected_counts),
                    "Window stream coverage differs from the frozen index")
            row = {
                "fold": fold, "condition": condition, "mask_seed": seed, "windows": len(windows),
                "sequences": len(unique), "mask_sha256": checksum.hexdigest(),
            }
            streams.append(row)
            print(json.dumps(row, separators=(",", ":")), flush=True)
    require(len(streams) == 50 and len({(row["fold"], row["condition"]) for row in streams}) == 50, "Duplicate or missing mask streams")
    eligible = sequence_counts[:, :, COUNT_INDEX["eligible_windows"]]
    ratios = np.divide(sequence_sum_ratios, eligible[:, :, None], out=np.full_like(sequence_sum_ratios, np.nan),
                       where=eligible[:, :, None] > 0)
    with (arguments.out_dir / "sequence_counts_private.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("sequence", "condition", *COUNTS, *(f"window_mean_{metric}" for metric, _ in METRICS)))
        for sequence, name in enumerate(names):
            for condition, ci in CONDITION_INDEX.items():
                writer.writerow((name, condition, *sequence_counts[sequence, ci], *ratios[sequence, ci]))
    return sequence_counts, ratios, streams


def summarize(numbers, sequence_ratios, names):
    groups = [choreography_group(name) for name in names]
    ordered = sorted(set(groups))
    group_idx = {group: index for index, group in enumerate(ordered)}
    group_for_row = np.array([group_idx[group] for group in groups], dtype=np.int64)
    n_groups = len(ordered)
    require(n_groups >= 2, "Domain needs at least two choreography groups")
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    indices = generator.integers(0, n_groups, size=(BOOTSTRAP_REPETITIONS, n_groups))
    shared = np.zeros((BOOTSTRAP_REPETITIONS, n_groups), dtype=np.int64)
    np.add.at(shared, (np.arange(BOOTSTRAP_REPETITIONS)[:, None], indices), 1)
    shared_hash = digest(shared.astype("<i8", copy=False).tobytes())

    geometry_rows, contrast_rows = [], []
    for endpoint, conditions in ENDPOINTS.items():
        condition_indices = [CONDITION_INDEX[condition] for condition in conditions]
        seq_ratio_grid = sequence_ratios[:, condition_indices, :]
        condition_counts = numbers[:, condition_indices, :]
        eligible = np.isfinite(seq_ratio_grid).all(axis=(1, 2))
        require(np.array_equal(eligible, (condition_counts[:, :, COUNT_INDEX["eligible_windows"]] > 0).all(axis=1)),
                "Ratios and eligible denominators differ")
        seq_rates = seq_ratio_grid[eligible].mean(axis=1)
        eligible_group = group_for_row[eligible]
        group_n = np.bincount(eligible_group, minlength=n_groups)
        denominators = shared @ group_n
        eligible_groups = int(np.count_nonzero(group_n))
        n_valid = int(np.count_nonzero(denominators))
        covered = condition_counts[eligible].sum(axis=(0, 1))
        candidates = condition_counts.sum(axis=(0, 1))
        gap_totals = (
            "bounded_frames", "single_endpoint_frames", "no_endpoint_frames",
            "bounded_gaps", "single_endpoint_gaps", "no_endpoint_gaps",
        )
        common = {
            "analysis_role": LABEL, "endpoint": endpoint, "conditions": ",".join(conditions),
            "eligible_sequences": int(eligible.sum()), "total_sequences": len(names),
            "eligible_choreography_groups": eligible_groups, "total_choreography_groups": n_groups,
            "candidate_condition_windows": int(condition_counts[:, :, COUNT_INDEX["windows"]].sum()),
            "covered_condition_windows": int(covered[COUNT_INDEX["eligible_windows"]]),
            "covered_sequence_condition_windows": int(covered[COUNT_INDEX["windows"]]),
            "zero_denominator_windows": int((condition_counts[:, :, COUNT_INDEX["windows"]]
                                             - condition_counts[:, :, COUNT_INDEX["eligible_windows"]]).sum()),
            "bootstrap_repetitions": BOOTSTRAP_REPETITIONS, "valid_bootstrap_draws": n_valid,
        }

        def descriptive_interval(values):
            point = float(np.mean(values) * 100) if len(values) else None
            if eligible_groups < 2 or n_valid != BOOTSTRAP_REPETITIONS:
                return point, None, None, "not_estimable"
            summed = np.bincount(eligible_group, weights=values, minlength=n_groups)
            draws = 100 * (shared @ summed) / denominators
            low, high = np.percentile(draws, [2.5, 97.5])
            require(np.isfinite(draws).all(), "Invalid bootstrap draw")
            return point, float(low), float(high), "estimated"

        for mi, (metric, denominator) in enumerate(METRICS):
            point, low, high, status = descriptive_interval(seq_rates[:, mi])
            num, den = int(covered[COUNT_INDEX[metric]]), int(covered[COUNT_INDEX[denominator]])
            geometry_rows.append({
                **common, "metric": metric, "denominator_kind": denominator,
                "numerator": num, "denominator": den, "pooled_percent": 100 * num / den if den else None,
                "sequence_equal_percent": point, "ci95_low": low, "ci95_high": high, "interval_status": status,
                **{key: int(covered[COUNT_INDEX[key]]) for key in gap_totals},
                **{f"candidate_{key}": int(candidates[COUNT_INDEX[key]]) for key in gap_totals},
            })
        metric_to_index = {metric: index for index, (metric, _) in enumerate(METRICS)}
        nr = (len(seq_rates), len(METRICS))
        require(seq_rates.shape == nr, "Per-sequence endpoint rate grid differs")
        for first, second in CONTRASTS:
            differences = seq_rates[:, metric_to_index[first]] - seq_rates[:, metric_to_index[second]]
            require(np.all(differences >= -1e-15), "Negative paired blind-width difference")
            point, low, high, status = descriptive_interval(differences)
            contrast_rows.append({
                **common, "first": first, "second": second, "paired_difference_pp": point,
                "ci95_low_pp": low, "ci95_high_pp": high, "interval_status": status,
            })
    require(len(geometry_rows) == len(ENDPOINTS) * len(METRICS) and len(contrast_rows) == len(ENDPOINTS) * len(CONTRASTS),
            "Aggregate grid is incomplete")
    return geometry_rows, contrast_rows, shared_hash, n_groups


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--approved-commit")
    parser.add_argument("--plan-sha256")
    args = parser.parse_args()
    require(not os.environ.get("CUDA_VISIBLE_DEVICES"), "G2a requires CUDA_VISIBLE_DEVICES to be empty")
    torch.set_num_threads(2)
    synthetic = synthetic_checks()
    print(json.dumps({"synthetic_checks_passed": synthetic}), flush=True)
    if args.synthetic_only:
        return
    require(all((args.snapshot, args.freeze, args.metadata, args.out_dir, args.approved_commit, args.plan_sha256)),
            "Formal execution requires the approved snapshot, freeze and metadata inputs, and a new outcome path")
    args.out_dir.mkdir(parents=False, exist_ok=False)
    started = timestamp()
    write_json(args.out_dir / "intent_private.json", {
        "started_at_utc": started, "analysis_role": LABEL, "approval": APPROVAL, "approved_commit": PLAN_COMMIT,
        "synthetic_checks_passed": synthetic,
    })
    try:
        windows, names, provenance = check_frozen_inputs(args)
        print(json.dumps({"preflight_passed": True, "fold_window_counts": [len(w) for w in windows]}), flush=True)
        counts, ratios, streams = run_mask_streams(args, windows, names)
        data, contrasts, draw_hash, n_groups = summarize(counts, ratios, names)
        output = args.out_dir / "publication"
        output.mkdir()
        geometry_file = output / "g2a_p3_geometry_post_hoc.csv"
        contrasts_file = output / "g2a_p3_contrasts_post_hoc.csv"
        write_csv(geometry_file, data)
        write_csv(contrasts_file, contrasts)
        manifest = {
            "analysis_role": LABEL, **SCOPE,
            "started_at_utc": started, "finished_at_utc": timestamp(),
            "approval": APPROVAL, "approved_plan_commit": PLAN_COMMIT,
            "execution_source_base_commit": args.approved_commit,
            "execution_source_base_note": "Approved Git snapshot plus separately fingerprinted mask-only statistics script",
            **provenance, "checkpoint_provenance": "not_applicable",
            "runtime": {
                "device": "CPU", "platform": platform.platform(), "processor": platform.machine(),
                "python": platform.python_version(), "pytorch": str(torch.__version__), "numpy": np.__version__,
                "torch_threads": torch.get_num_threads(),
            },
            "frames": FRAMES, "stride": STRIDE, "joints": JOINTS, "batch_size": BATCH,
            "sequences": len(names), "choreography_groups": n_groups, "windows": sum(len(w) for w in windows),
            "condition_windows": sum(row["windows"] for row in streams),
            "mask_stream_digest_format": "Raw uint8 C-order bytes in batch/sequence window order [window,frame,joint]",
            "mask_streams": streams, "widths": WIDTHS, "endpoints": ENDPOINTS,
            "synthetic_checks_passed": synthetic,
            "bootstrap": {
                "unit": "genre + choreography; sorted pooled groups sampled with replacement",
                "repetitions": BOOTSTRAP_REPETITIONS, "seed": BOOTSTRAP_SEED,
                "interval_percentiles": [2.5, 97.5], "shared_draw_counts_sha256": draw_hash,
                "draw_counts_digest_format": "little-endian signed 64-bit C-order counts",
            },
            "window_weighting": "equal eligible windows per sequence, then equal conditions within L/W and equal sequences",
            "pooled_counts": "sum counts over included sequences and conditions; point estimate only",
            "rows": {geometry_file.name: len(data), contrasts_file.name: len(contrasts)},
            "output_sha256": {path.name: digest(path.read_bytes()) for path in (geometry_file, contrasts_file)},
        }
        write_json(output / "g2a_p3_manifest_post_hoc.json", manifest)
        print(json.dumps({"completed": True, "geometry_rows": len(data), "contrast_rows": len(contrasts)}), flush=True)
    except Exception as error:
        write_json(args.out_dir / "failure_private.json", {
            "failed_at_utc": timestamp(), "analysis_role": LABEL,
            "exception": type(error).__name__, "detail": str(error),
        })
        raise


if __name__ == "__main__":
    main()
