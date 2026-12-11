"""Paired, descriptive summaries of the approved G3 K4L comparisons."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math

import numpy as np


METHODS = ("B3_K5", "B3_K4L", "B3_K4Lw")
FOLDS = range(5)
SEEDS = (20261201, 20261202, 20261203)
CONDITIONS = (
    "limb24", "limb36", "limb48", "limb60", "limb72", "limb84", "limb96",
    "temporal32", "temporal48", "mixed",
)
SCOPES = {condition: (condition,) for condition in CONDITIONS} | {
    "L": ("limb60", "limb72", "limb84", "limb96"),
    "W": ("temporal32", "temporal48"),
}
BOOTSTRAP_REPETITIONS = 10_000
BOOTSTRAP_SEED = 20261114


def _integer(value: object) -> int:
    """Read an integer from an evaluation record or its CSV representation."""
    if isinstance(value, bool):
        raise ValueError("Boolean supplied for an integer field")
    number = int(value)
    if not isinstance(value, str) and number != value:
        raise ValueError(f"Expected an integer, got {value!r}")
    return number


def comparison_rows(
    reference_rows: Iterable[Mapping[str, object]],
    candidate_rows: Iterable[Mapping[str, object]],
    groups: Mapping[str, str | tuple[str, str]],
) -> list[dict[str, object]]:
    """Summarize the complete window-mean MPJPE grid for the frozen sequence roster.

    Each input row describes one fold/seed/method/condition/sequence and contains
    `windows` and `mpjpe_window_mean`. Use only the frozen B3_K5 rows as reference.
    The caller must verify provenance against the approved C and G3 freezes.
    """
    sequences = sorted(groups)
    paired_groups = [groups[name] for name in sequences]
    unique_groups = sorted(set(paired_groups))
    if len(unique_groups) < 2:
        raise ValueError("G3 cluster intervals require at least two choreography groups")
    positions = {sequence: position for position, sequence in enumerate(sequences)}
    grid = np.full((len(METHODS), len(CONDITIONS), len(SEEDS), len(sequences)), np.nan)
    folds_by_sequence: dict[str, int] = {}
    folds_by_group: dict[str | tuple[str, str], int] = {}
    window_counts: dict[str, int] = {}
    missing_counts: dict[tuple[str, str], int] = {}
    indices_by_sequence: dict[str, int] = {}
    sequences_by_index: dict[int, str] = {}
    optional_counts = dict.fromkeys(("mask_seed", "missing_points", "sequence_index"), 0)

    for records, allowed_methods in ((reference_rows, METHODS[:1]), (candidate_rows, METHODS[1:])):
        for row in records:
            try:
                sequence, condition, method = (row[field] for field in ("sequence", "condition", "method"))
                fold, seed, windows = (_integer(row[field]) for field in ("fold", "seed", "windows"))
                value = float(row["mpjpe_window_mean"])
                if method not in allowed_methods or fold not in FOLDS:
                    raise ValueError("Unexpected method or fold")
                cell = (METHODS.index(method), CONDITIONS.index(condition), SEEDS.index(seed), positions[sequence])
                if windows <= 0 or not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid window support or window-mean MPJPE")
                if np.isfinite(grid[cell]):
                    raise ValueError("Duplicate G3 sequence cell")
                if folds_by_sequence.setdefault(sequence, fold) != fold:
                    raise ValueError("Sequence crosses test folds")
                if folds_by_group.setdefault(groups[sequence], fold) != fold:
                    raise ValueError("Choreography group crosses test folds")
                if window_counts.setdefault(sequence, windows) != windows:
                    raise ValueError("Window count differs across paired sequence cells")
                if "mask_seed" in row:
                    mask_seed = _integer(row["mask_seed"])
                    if mask_seed != 20271101 + cell[1]:
                        raise ValueError("Mask seed differs from the frozen condition")
                    optional_counts["mask_seed"] += 1
                if "missing_points" in row:
                    count = _integer(row["missing_points"])
                    if count <= 0 or missing_counts.setdefault((sequence, condition), count) != count:
                        raise ValueError("Missing-point support differs across paired sequence cells")
                    optional_counts["missing_points"] += 1
                if "sequence_index" in row:
                    index = _integer(row["sequence_index"])
                    if (
                        index < 0
                        or indices_by_sequence.setdefault(sequence, index) != index
                        or sequences_by_index.setdefault(index, sequence) != sequence
                    ):
                        raise ValueError("Sequence index differs across paired cells")
                    optional_counts["sequence_index"] += 1
                grid[cell] = value
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"Invalid G3 result row {row!r}: {error}") from error

    if not np.isfinite(grid).all() or set(folds_by_sequence.values()) != set(FOLDS):
        raise ValueError("Incomplete G3 grid for the frozen sequence roster and all five folds")
    for field, count in optional_counts.items():
        if count not in (0, grid.size):
            raise ValueError(f"Partial {field} coverage in G3 sequence records")

    means_by_seed = grid.mean(axis=2)
    scope_values = np.stack([
        means_by_seed[:, [CONDITIONS.index(condition) for condition in members]].mean(axis=1)
        for members in SCOPES.values()
    ], axis=1)
    point_means = scope_values.mean(axis=-1)

    # Use the same sorted-group draw counts and RNG as kernel_inference and G1.
    group_positions = {group: position for position, group in enumerate(unique_groups)}
    group_ids = np.asarray([group_positions[group] for group in paired_groups])
    group_sizes = np.bincount(group_ids, minlength=len(unique_groups))
    group_sums = np.zeros((len(unique_groups), len(METHODS), len(SCOPES)), dtype=np.float64)
    np.add.at(group_sums, group_ids, scope_values.transpose(2, 0, 1))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = rng.integers(len(unique_groups), size=(BOOTSTRAP_REPETITIONS, len(unique_groups)))
    counts = np.zeros((BOOTSTRAP_REPETITIONS, len(unique_groups)), dtype=np.int64)
    np.add.at(counts, (np.arange(BOOTSTRAP_REPETITIONS)[:, None], sampled), 1)
    draws = (counts @ group_sums.reshape(len(unique_groups), -1)).reshape(
        BOOTSTRAP_REPETITIONS, len(METHODS), len(SCOPES)
    ) / (counts @ group_sizes)[:, None, None]
    if not np.isfinite(point_means).all() or not np.isfinite(draws).all():
        raise ValueError("Non-finite G3 aggregate or bootstrap draw")

    rows = []
    for method_index, comparison_role in enumerate(("primary", "sensitivity"), start=1):
        for scope_index, (scope, conditions) in enumerate(SCOPES.items()):
            reference = float(point_means[0, scope_index])
            comparator = float(point_means[method_index, scope_index])
            difference = comparator - reference
            comparator_draws = draws[:, method_index, scope_index]
            difference_draws = comparator_draws - draws[:, 0, scope_index]
            difference_low, difference_high = np.quantile(difference_draws, (0.025, 0.975))
            positive_draws = comparator_draws > 0
            gain_low = gain_high = None
            if positive_draws.all():
                gain_draws = 100 * (difference_draws / comparator_draws)
                gain_low, gain_high = np.quantile(gain_draws, (0.025, 0.975)).tolist()
            rows.append({
                "analysis_role": "post_hoc",
                "comparison_role": comparison_role,
                "reference_method": METHODS[0],
                "comparator_method": METHODS[method_index],
                "scope": scope,
                "paired_sequences": len(sequences),
                "paired_choreography_groups": len(unique_groups),
                "paired_windows": sum(window_counts.values()) * len(SEEDS) * len(conditions),
                "reference_mpjpe_window_mean": reference,
                "comparator_mpjpe_window_mean": comparator,
                "comparator_minus_reference_mpjpe_window_mean": difference,
                "difference_ci95_low": float(difference_low),
                "difference_ci95_high": float(difference_high),
                "gain_percent": 100 * (difference / comparator) if comparator > 0 else None,
                "gain_ci95_low": gain_low,
                "gain_ci95_high": gain_high,
                "gain_missing_reason": "zero_comparator_mean" if comparator == 0 else None,
                "gain_interval_missing_reason": "zero_comparator_draw" if not positive_draws.all() else None,
                "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "gain_bootstrap_valid_draws": int(positive_draws.sum()),
            })
    return rows
