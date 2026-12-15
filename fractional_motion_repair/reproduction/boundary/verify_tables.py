"""Check the released aggregate data without opening any motion files or networks."""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = {"aist": ("saits", "patch_transformer", "bigru", "transformer"),
          "lafan": ("saits", "patch_transformer")}
SEEDS = (20261201, 20261202, 20261203)
TASKS = {"L": ("limb60", "limb72", "limb84", "limb96"), "W": ("temporal32", "temporal48")}
PREDICTORS = ("original", "observed_bridge", "full", "edge_only", "constant", "exponential",
              "independent", "ordered", "zero_speed", "monotone")
PROFILES = ("full", "edge_only", "constant", "exponential", "independent", "ordered", "monotone")
METRICS = ("mpjpe", "junction", "velocity", "acceleration", "bone")
KEY = ["dataset", "fold", "backbone", "seed"]
SPLITS = {"aist": {0: 273, 1: 310, 2: 213, 3: 295, 4: 272}, "lafan": {1: 18, 2: 18, 3: 13, 4: 15}}
ROOT = Path(__file__).resolve().parents[2] / "results/revision"
SIZES = {"fits": 84, "profiles": 84 * 127, "timing": 16, "training": 24, "scores": 768,
         "effects": 800, "splits": 1716, "diagnostics": 84 * 7,
         "pcr_training": 15, "pcr_effects": 20}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(actual, expected, label, atol=1e-11):
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=atol, equal_nan=False, err_msg=label)


def unique_index(table, columns):
    indexed = table.set_index(columns)
    require(indexed.index.is_unique, f"Duplicate row for {columns}")
    return indexed


def objects(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def load_tables(root, primary_only=False):
    names = ["boundary_manifest.json"]
    if not primary_only:
        names.extend(["boundary_diagnostics_manifest.json", "boundary_pcr_manifest.json"])
    # Keep round-trip precision for the gain bounds on older pandas versions.
    version = tuple(map(int, pd.__version__.split(".")[:2]))
    options = {} if version >= (3, 1) else {"float_precision": "round_trip"}
    tables = {}
    for filename in names:
        manifest = objects(root, filename)
        for name, evidence in manifest["tables"].items():
            key = Path(name).stem.removeprefix("boundary_")
            require(key in SIZES and name == "boundary_" + key + ".csv" and key not in tables, name)
            file = root / name
            require(hashlib.sha256(file.read_bytes()).hexdigest() == evidence["sha256"], "Hash error in " + name)
            table = pd.read_csv(file, **options)
            require(len(table) == evidence["rows"] == SIZES[key], "Incomplete table " + name)
            tables[key] = table
    need = set(SIZES) - ({"diagnostics", "pcr_training", "pcr_effects"} if primary_only else set())
    require(set(tables) == need, "Incomplete release")
    return tables


def validate_splits(t, manifest):
    splits = {(d, f) for d in MODELS for f in SPLITS[d]}
    require(manifest["subject5_accessed"] is False and manifest["aist_cluster_bootstraps"] == 10000
            and manifest["aist_bootstrap_seed"] == 20261114, "Incorrect evaluation protocol")
    require(len(manifest["splits"]) == 9, "Incorrect partition count")
    for item in manifest["splits"]:
        d, f = item["dataset"], item["fold"]
        splits.remove((d, f))
        require(item["evaluation"]["sequences"] == SPLITS[d][f], "Wrong sequence count")
        require(item["calibration"]["roster_sha256"] != item["evaluation"]["roster_sha256"],
                "Unexpectedly identical calibration and evaluation rosters")
        require(len(item["calibration"]["mask_sha256"]) == 6 and len(item["evaluation"]["mask_sha256"]) == 10,
                "Missing mask conditions")
        require(len(item["fits_sha256"]) == 3 * len(MODELS[d])
                and len(item["results_sha256"]) == 3 * len(MODELS[d]) + 1, "Incorrect model count")
    require(not splits, "Missing rotation")
    group = ["dataset", "backbone", "arm", "scope"]
    scores = unique_index(t["scores"], group)
    component = unique_index(t["splits"], group + ["fold", "seed"])
    require(np.isfinite(scores[list(METRICS)].values).all() and (scores[list(METRICS)] > 0).all().all(),
            "Invalid main metrics")
    require(np.isfinite(component[list(METRICS)].values).all(), "Missing primary split values")
    for d, methods in MODELS.items():
        pairs = [*product(methods, PREDICTORS), ("interpolation", "linear"), ("interpolation", "pchip")]
        for (m, arm), (task, durations) in product(pairs, TASKS.items()):
            key = (d, m, arm, task)
            seeds = (0,) if m == "interpolation" else SEEDS
            target = scores.loc[key, list(METRICS)].to_numpy(float)
            parts = [scores.loc[(d, m, arm, scope), list(METRICS)].to_numpy(float) for scope in durations]
            equal(target, np.mean(parts, axis=0), "Duration pooling")
            cells = [(*key, fold, seed) for fold in SPLITS[d] for seed in seeds]
            detail = component.loc[cells]
            counts = [n for n in SPLITS[d].values() for _ in seeds]
            equal(detail.n, counts, "Split cardinalities")
            equal(target, np.average(detail[list(METRICS)].to_numpy(float), axis=0, weights=counts),
                  "Sequence-weighted fold and seed pooling")
    columns = ["dataset", "scope", "backbone", "comparator", "arm", "metric"]
    for name in ("effects", "pcr_effects"):
        if name not in t:
            continue
        require(not t[name].duplicated(columns).any(), "Duplicate contrasts")
        for row in t[name].itertuples():
            d, m, s = row.dataset, row.backbone, row.scope
            require(row.n == sum(SPLITS[d].values()) and 0 <= row.improved_sequences <= row.n,
                    "Invalid comparison support")
            equal(row.corrected, scores.loc[(d, m, "monotone", s), row.metric], "MBC score")
            if row.arm != "pcr":
                equal(row.baseline, scores.loc[(d, row.comparator, row.arm, s), row.metric], "Reference score")
            equal(row.absolute_gain, row.baseline - row.corrected, "Absolute change")
            equal(row.percent_gain, 100 * row.absolute_gain / row.baseline, "Relative change")
            if d == "aist":
                require(np.isfinite([row.lower, row.upper]).all() and row.lower <= row.upper, "Interval error")
            else:
                require(pd.isna(row.lower) and pd.isna(row.upper), "Unexpected performer interval")
    return len(component)


def validate_profiles(t):
    from check_run_tables import interval_solution
    fit = unique_index(t["fits"], KEY)
    expected = {(d, f, m, s) for d in MODELS for f in SPLITS[d] for m in MODELS[d] for s in SEEDS}
    require(set(fit.index) == expected and fit.checkpoint_sha256.nunique() == 84, "Fit roster mismatch")
    require(fit.speed.between(0, 1).all() and fit.optimality_gap.max() < 1e-10
            and fit.max_protected_increase.max() < 1e-11, "Fit check failed")
    require((fit.groupby(level=["dataset", "fold"]).speed.nunique() == 1).all(), "Inconsistent velocity fit")
    worst_gap = 0.
    unique = unique_index(t["profiles"], KEY + ["depth"])
    for key, table in unique.groupby(level=KEY):
        table = table.droplevel(KEY).sort_index()
        equal(table.index.values, np.arange(1, 128), "Depth grid")
        a, b, w, caps = table[["quadratic", "linear", "monotone", "caps"]].values.T
        require(np.isfinite(table.values).all() and np.min(a) >= 0 and np.min(w) >= 0
                and np.max(caps) <= 1 and np.all(w <= caps) and np.max(np.diff(w)) <= 0,
                "Invalid monotone profile")
        row = fit.loc[key]
        equal(w[0], row.first_gain, "First gain")
        supported = int(np.sum(np.cumprod(a > 0)))
        x = interval_solution(a[:supported], b[:supported], caps[:supported])
        equal(w[:supported], x, "Interval characterization", atol=1e-10)
        require(not np.any(w[supported:]), "Nonzero unsupported depths")
        equal(w.sum(), row.gain_mass, "Gain mass")
        require(np.count_nonzero(w) == row.positive_depths, "Support size")
        equal(a @ (w*w), row.certified_reduction, "Tail lower bound")
        q = b*w - a*w*w
        require(np.cumsum((q-a*w*w)[::-1]).min() >= -1e-11 and q.min() >= -1e-11,
                "Tail guarantee failed")
        require(q.sum() <= row.observed_reduction + 1e-11, "Actual reduction below guarantee")
        # Independent first-order check. Solve the linear problem by prefix minima.
        g = 2*a*w - b
        heights = np.r_[np.minimum.accumulate(caps), 0.]
        minima = np.minimum.accumulate(np.r_[0., g.cumsum()])[1:]
        gap = g @ w + np.diff(heights) @ minima
        require(abs(gap) < 1e-10, "Suboptimal ordered solution")
        worst_gap = max(worst_gap, abs(gap))
    train = unique_index(t["training"], KEY)
    require(set(train.index) == {k for k in expected if k[0] == "lafan"}, "Missing transfer training")
    equal(train.selected_epoch, fit.loc[train.index, "epoch"], "Checkpoint choice")
    require((train.selected_epoch <= train.epochs).all() and train.epochs.between(1, 300).all(),
            "Invalid training length")
    timer = t["timing"]
    require((timer.repeats == 50).all() and (timer.batch == 32).all()
            and (timer.median_ms > 0).all() and (timer.q25_ms <= timer.median_ms).all()
            and (timer.q75_ms >= timer.median_ms).all(), "Timing check")
    if "diagnostics" in t:
        diag = unique_index(t["diagnostics"], KEY + ["arm"])
        require(set(diag.index) == {(*k, a) for k in expected for a in PROFILES}, "Diagnostic grid")
        chosen = diag.xs("monotone", level="arm")
        equal(chosen.actual_reduction, fit.loc[chosen.index, "observed_reduction"], "Calibration replay")
        require((chosen.positive_upper == 0).all() and (chosen.increased_losses == 0).all()
                and (chosen.optimality_gap_bound >= 0).all(), "Calibration failure")
        require((diag.two_stat_reduction <= diag.finite_reduction + 1e-11).all()
                and (diag.finite_reduction <= diag.actual_reduction + 1e-11).all()
                and (diag.increased_losses <= diag.positive_upper).all(), "Envelope ordering")
        extra = t["pcr_training"]
        require(set(zip(extra.fold, extra.seed)) == set(product(range(5), SEEDS))
                and extra.max_comparison_discrepancy.max() <= 1e-6
                and extra.max_feature_discrepancy.max() <= 1e-6, "PCR correspondence")
    return worst_gap


def check_inputs(root, manifest, source):
    info = objects(root, "boundary_inputs.json")
    script = Path(__file__).with_name("check_cache.py").read_bytes()
    require(info["script_sha256"] == hashlib.sha256(script).hexdigest() and
            info["subject5_accessed"] is False, "Input summary changed")
    for name, value in info["aist"]["cache_sha256"].items():
        require(value == source["cache_sha256"][name], "AIST++ normalized archive mismatch")
    for data, frames, n in (("aist", 1078024, 8974), ("lafan", 406819, 3206)):
        require(info[data]["frames"] == frames and info[data]["evaluation_windows"] == n,
                "Different motion or window counts")
    require(info["aist"]["coordinates_at_limit"] == 3, "Different normalized AIST++ inputs")
    for item in manifest["splits"]:
        dataset, f = item["dataset"], item["fold"]
        roles = info[dataset]["folds_in_order"][f if dataset == "aist" else f-1]
        if dataset == "lafan":
            require(item["input_hashes"] == info[dataset]["cache_sha256"], "LaFAN1 data mismatch")
        for idx, name in enumerate(("calibration", "evaluation"), 1):
            require(roles[name+"_windows"] == item[name]["windows"] and
                    roles["sequences"][idx] == item[name]["sequences"], "Wrong window stream")


def check_training(root, tables, pcr):
    state = objects(root, "boundary_stopping.json")
    script = Path(__file__).with_name("check_stopping.py").read_bytes()
    require(state["script_sha256"] == hashlib.sha256(script).hexdigest()
            and state["subject5_accessed"] is False, "Training check changed")
    records = unique_index(pd.DataFrame(state["lafan"]), KEY[1:])
    train = unique_index(tables["training"], KEY[1:])
    require(len(records) == 24 and set(records.index) == set(train.index), "Training roster")
    records = records.loc[train.index]
    for field in ("epochs", "selected_epoch", "amp_skips"):
        equal(records[field], train[field], "Different LaFAN1 training summary")
    fits = tables["fits"].query("dataset == 'lafan'").set_index(KEY[1:]).loc[train.index]
    require((records.checkpoint_sha256 == fits.checkpoint_sha256).all(), "Different trained weights")
    equal(records.updates + records.amp_skips, train.epochs * (train.train_windows // 16),
          "Incorrect update counts")
    cols = ["fold", "seed"]
    secondary = unique_index(pd.DataFrame(state["pcr"]), cols)
    trains = unique_index(tables["pcr_training"], cols)
    weights = unique_index(pd.DataFrame(pcr["records"]), cols)
    require(len(secondary) == 15 and set(secondary.index) == set(trains.index) == set(weights.index),
            "PCR training roster")
    for field in ("epochs", "selected_epoch"):
        equal(secondary.loc[trains.index, field], trains[field], "PCR history mismatch")
    require((secondary.loc[weights.index, "weights_sha256"] == weights.weights_sha256).all(),
            "PCR weights differ")


def regional_summary(splits):
    """Descriptive sizes of observed increases, after the registered count comparison."""
    from check_transfer import BINS
    index = KEY + ["scope", "arm"]
    values = unique_index(splits.loc[splits.backbone != "interpolation"], index)
    base = values.xs("original", level="arm")[list(BINS)].sort_index()
    require(base.shape == (168, 6) and (base > 0).all().all(), "Regional denominators changed")
    changes = {}
    for arm in ("monotone", "ordered", "exponential", "full", "edge_only"):
        other = values.xs(arm, level="arm")[list(BINS)].sort_index()
        require(other.index.equals(base.index) and other.notna().all().all(), "Regional support")
        changes[arm] = (other - base).to_numpy()
    report = {}
    tol = 1e-11
    for arm, delta in changes.items():
        higher = delta > tol
        percent = (100 * delta / base.to_numpy())[higher]
        report[arm] = dict(increased=int(higher.sum()), decreased=int((delta < -tol).sum()),
                           tied=int((abs(delta) <= tol).sum()), increased_at_17_plus=int(higher[:, -1].sum()),
                           min_increase_percent=float(percent.min()) if percent.size else None,
                           max_increase_percent=float(percent.max()) if percent.size else None,
                           mbc_improved_on_increases=int((changes["monotone"][higher] < -tol).sum()),
                           mbc_tied_on_increases=int((abs(changes["monotone"][higher]) <= tol).sum()))
    return report


def interior_summary(tables):
    """Express the interior lower bounds as percentages of the original full loss."""
    profiles = tables["profiles"].copy()
    profiles["energy"] = profiles.quadratic * profiles.monotone**2
    profiles = profiles.sort_values(KEY + ["depth"])
    limits = profiles.groupby(KEY).caps.cummin()
    profiles["pre_solve"] = profiles.quadratic * limits**2 / 4
    profiles["guarantee"] = profiles.linear * profiles.monotone - profiles.energy
    require(np.array_equal(limits > 0, profiles.monotone > 0), "Support from gain limits")
    require((profiles.monotone + 1e-11 >= limits / 2).all(), "Lower bound on each gain")
    calibration = tables["diagnostics"].query("arm == 'monotone'")
    total = unique_index(calibration, KEY).baseline
    require(len(total) == 84 and total.min() > 0, "Baseline error for interior comparisons")
    report = {}
    for start in (2, 17):
        sub = profiles[profiles.depth >= start]
        bounds = sub.groupby(KEY)[["energy", "guarantee", "pre_solve"]].sum().div(total, axis=0) * 100
        require(len(bounds) == 84 and np.isfinite(bounds).all().all(), "Interior calculation")
        require((bounds.guarantee + 1e-10 >= bounds.energy).all(), "Interior lower bound")
        require((bounds.energy + 1e-10 >= bounds.pre_solve).all(), "Bound before pooling")
        require(np.array_equal(bounds.energy > 0, bounds.pre_solve > 0), "Support for each tail")
        report[str(start)] = dict(positive=int((bounds.energy > 0).sum()),
                                  medians=bounds.groupby("dataset").median().to_dict(orient="index"))
    gains = unique_index(profiles[profiles.depth == 17], KEY).monotone.rename("gain17")
    splits = tables["splits"].query("arm in ['original', 'monotone']")
    deep = splits.pivot(index=KEY + ["scope"], columns="arm", values="depth_17_plus").join(gains, on=KEY)
    require(len(deep) == 168 and deep.notna().all().all(), "Deepest group")
    for active in (True, False):
        entries = deep[(deep.gain17 > 0) == active]
        diff = entries.monotone - entries.original
        report["positive_gain" if active else "zero_gain"] = dict(
            count=len(diff), lower=int((diff < -1e-11).sum()), tied=int((abs(diff) <= 1e-11).sum()),
            higher=int((diff > 1e-11).sum()))
    return report


def check(root, primary_only=False):
    tables = load_tables(root, primary_only)
    manifest = objects(root, "boundary_manifest.json")
    observed = None
    n = validate_splits(tables, manifest)
    gap = validate_profiles(tables)
    if all(item["role"] != "independent_refit" for item in manifest["splits"]):
        observed = regional_summary(tables["splits"])
        source = objects(root, "boundary_training_archive.json")
        check_inputs(root, manifest, source)
        archive = unique_index(pd.DataFrame(source["training_receipts"]), KEY[1:])
        models = tables["fits"].query("dataset == 'aist'").set_index(KEY[1:])
        require(len(archive) == 60 and set(archive.index) == set(models.index), "AIST++ roster mismatch")
        archive = archive.loc[models.index]
        require((archive.checkpoint_sha256 == models.checkpoint_sha256).all(), "Different AIST++ weights")
        equal(archive.selected_epoch, models.epoch, "Archive checkpoint epoch")
        require(archive.trained_epochs.sum() == source["epochs_checked"] == 8129, "Training length mismatch")
        for item in manifest["splits"]:
            if item["dataset"] == "aist":
                require(item["input_hashes"]["d1b"] == source["archive_sha256"], "Archive mismatch")
        if not primary_only:
            from check_transfer import generate
            require((root/"boundary_transfer.csv").read_bytes() == generate(root),
                    "Regional comparisons disagree")
            rebuilt = objects(root, "boundary_reconstruction.json")
            require(rebuilt["with_pcr"] and rebuilt["subject5_accessed"] is False and
                    (rebuilt["scores"], rebuilt["split_rows"], rebuilt["pairs"],
                     rebuilt["quantile_endpoints"]) == (768,1716,820,1160), "Incomplete reconstruction")
            script = Path(__file__).with_name("check_run_tables.py").read_bytes()
            require(hashlib.sha256(script).hexdigest() == rebuilt["script_sha256"], "Recheck code changed")
            for name in ("boundary_manifest.json", "boundary_pcr_manifest.json"):
                require(rebuilt["manifest_sha256"][name] == hashlib.sha256((root/name).read_bytes()).hexdigest(),
                        "Mismatched reconstruction record")
            require(rebuilt["largest_absolute_difference"] <= 1e-10 and
                    rebuilt["largest_interval_difference"] <= 5e-9 and
                    rebuilt["max_sequence_pcr_pairing_difference"] < 1e-6, "Reconstruction failed")
            for d,nfits in (("aist",60),("lafan",24)):
                audit = rebuilt["calibration_profiles"][d]
                require(audit["profiles"] == nfits and
                        audit["statistics_min_median_max"]["solver_difference"][-1] < 1e-10,
                        "Interval optimization disagrees with the fitted curves")
    if not primary_only:
        pcr = objects(root, "boundary_pcr_manifest.json")
        diag = objects(root, "boundary_diagnostics_manifest.json")
        if (root/"boundary_stopping.json").exists() or all(
                row["role"] != "independent_refit" for row in manifest["splits"]):
            check_training(root, tables, pcr)
        expected = tables["fits"].query("dataset == 'aist' and backbone == 'saits'")
        require({p["checkpoint_sha256"] for p in pcr["records"]} == set(expected.checkpoint_sha256),
                "PCR backbone set differs")
        require(len(diag["records"]) == 84 and len(pcr["records"]) == 15, "Incomplete auxiliary records")
    print(json.dumps({"verified_rows": {k: len(v) for k, v in tables.items()},
                      "split_rows_recombined": n, "max_quadratic_linearization_gap": gap,
                      "descriptive_regional_changes": observed,
                      "interior": interior_summary(tables) if observed and not primary_only else None}, indent=2))
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--primary-only", action="store_true")
    opts = parser.parse_args()
    check(opts.data, opts.primary_only)
