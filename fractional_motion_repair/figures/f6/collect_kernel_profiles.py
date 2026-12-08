"""Export aggregate tap profiles from the PR #17 inner-validation checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from bridge_ablation import TRAINING_SEEDS
from fractional_screen import build_long_expert
from kernel_diagnostics import kernel_profiles
from kernel_shapes import selected_profile


GROUPS = ("B3_K5", "B3_K6")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(args: argparse.Namespace) -> None:
    manifest = json.loads(args.shape_manifest.read_bytes())
    if (
        manifest["stage"] != "exploratory_kernel_shapes"
        or manifest["checkpoint_selection"] != "inner_validation"
        or manifest["test_set_accessed"] is not False
    ):
        raise ValueError("Expected the reviewed inner-validation kernel-shape manifest")
    import kernel_shapes

    source = Path(kernel_shapes.__file__).resolve().parent
    for name, expected in manifest["analysis_source_sha256"].items():
        if sha256(source / name) != expected:
            raise ValueError(f"Archived kernel diagnostic source differs for {name}")

    expected_pairs = set(product(range(5), TRAINING_SEEDS))
    with args.shape_fits.open(newline="", encoding="utf-8") as handle:
        fits = list(csv.DictReader(handle))
    fit_by_band = {
        (int(row["fold"]), int(row["seed"]), int(row["band"])): row
        for row in fits if row["family"] == "power_law" and row["fit_status"] == "ok"
    }
    if len(fits) != 135 or set(fit_by_band) != {(*pair, band) for pair in expected_pairs for band in (1, 2, 3)}:
        raise ValueError("Incomplete PR #17 K6 fit grid")

    rows = []
    for method in GROUPS:
        checkpoints = manifest["checkpoints"][method]
        if len(checkpoints) != len(expected_pairs) or {(r["fold"], r["seed"]) for r in checkpoints} != expected_pairs:
            raise ValueError(f"Incomplete selected-checkpoint grid for {method}")
        profiles = []
        for record in checkpoints:
            fold, seed = record["fold"], record["seed"]
            if method == "B3_K5":
                directory = args.stable_runs_dir / f"fold{fold}" / f"seed{seed}" / "bridges"
            else:
                directory = args.runs_dir / f"fold{fold}" / f"seed{seed}" / "k6"
            item = selected_profile(directory, method, fold, seed)
            if item["metadata"] != {k: v for k, v in record.items() if k != "bands"}:
                raise ValueError(f"Selected-checkpoint identity differs for {method}, fold {fold}, seed {seed}")
            profile = np.asarray(item["profiles"], dtype=np.float64)
            if profile.shape != (3, 97) or not np.isfinite(profile).all() or (profile <= 0).any():
                raise ValueError(f"Invalid normalized profile for {method}, fold {fold}, seed {seed}")
            np.testing.assert_allclose(profile.sum(axis=-1), 1, rtol=0, atol=3e-7)
            for index, band in enumerate(record["bands"]):
                np.testing.assert_allclose(
                    [profile[index, 0], profile[index] @ np.arange(profile.shape[-1])],
                    [band["zero_lag_mass"], band["mean_lag_frames"]], rtol=1e-6, atol=1e-8,
                )
                if method == "B3_K6":
                    fit = fit_by_band[fold, seed, band["band"]]
                    if fit["checkpoint_sha256"] != record["checkpoint_sha256"]:
                        raise ValueError("Fit and selected-checkpoint hashes differ")
                    np.testing.assert_allclose(
                        [float(fit["zero_lag_mass"]), float(fit["mean_lag_frames"])],
                        [band["zero_lag_mass"], band["mean_lag_frames"]], rtol=0, atol=0,
                    )
            profiles.append(profile)

        stack = np.stack(profiles)
        mean = stack.mean(axis=0)
        low, median, high = np.quantile(stack, (0.1, 0.5, 0.9), axis=0)
        initial_expert, _ = build_long_expert(method)
        initial = kernel_profiles(initial_expert).numpy()
        if initial.shape != mean.shape or not np.isfinite(initial).all() or (initial <= 0).any():
            raise ValueError(f"Invalid initialization profile for {method}")
        np.testing.assert_allclose(initial.sum(axis=-1), 1, rtol=0, atol=3e-7)
        for band, lag in product(range(mean.shape[0]), range(mean.shape[1])):
            rows.append({
                "method": method, "band": band + 1, "lag_frames": lag, "checkpoints": len(profiles),
                "initial_weight": float(initial[band, lag]), "selected_mean_weight": mean[band, lag],
                "selected_median_weight": median[band, lag],
                "selected_p10_weight": low[band, lag], "selected_p90_weight": high[band, lag],
            })

    with args.out.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "rows": len(rows), "checkpoints": len(expected_pairs) * len(GROUPS), "test_set_accessed": False,
        "shape_manifest_sha256": sha256(args.shape_manifest), "shape_fits_sha256": sha256(args.shape_fits),
        "tap_profiles_sha256": sha256(args.out),
    }))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs-dir", "stable-runs-dir", "shape-manifest", "shape-fits", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
