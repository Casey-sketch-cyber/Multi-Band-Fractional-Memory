"""Verify the matched adaptation and publish only fold and dataset summaries."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from aggregate_boundary import cluster_draws, paired_effects
from boundary_data import require
from boundary_evaluation import GROUPS, METRICS, PRIMARY
from boundary_pcr import ADDENDUM_SHA, WHEEL_SHA
from bridge_ablation import TRAINING_SEEDS
from kernel_test import digest, read_json, verify_file, write_json


def summarize(root: Path, output: Path):
    tables = defaultdict(list)
    names, scores, records = [], [], []
    for fold in range(5):
        folder = root / "pcr" / f"fold{fold}"
        parent = root / "aist" / f"fold{fold}"
        input_set = read_json(verify_file(read_json(parent / "complete.json")["freeze"]))
        frozen = folder / "frozen.json"
        fits = read_json(frozen)["fits"]
        require(set(fits) == {f"saits-{s}" for s in TRAINING_SEEDS}, "Incomplete PCR split")
        order, block = None, []
        for seed in TRAINING_SEEDS:
            key = f"saits-{seed}"
            meta = read_json(verify_file(fits[key]))
            weights = verify_file(meta["weights"])
            ref = input_set["calibrations"][key]
            info = meta["binding"]
            require((info["seed"], info["fold"], info["plan_sha256"], info["pcr_wheel"]) ==
                    (seed, fold, ADDENDUM_SHA, WHEEL_SHA) and info["feature_check"]["max_error"] <= 1e-6
                    and info["calibration_sha256"] == ref["sha256"]
                    and info["base_sha256"] == read_json(verify_file(ref))["checkpoint_sha256"],
                    "PCR provenance mismatch")
            result = folder / (key + "-result.json")
            record = read_json(result)
            data = record["result"]
            require(record["freeze"] == digest(frozen) == read_json(folder / (key + ".intent.json"))["freeze"]
                    and data["conditions"] == list(PRIMARY) and data["metrics"] == list(METRICS[:5])
                    and data["arms"] == ["original", "monotone", "pcr"] and data["max_mismatch"] < 1e-6,
                    "PCR result mismatch")
            if order is None:
                order = data["names"]
            require(data["names"] == order, "Unpaired PCR sequences")
            values = np.asarray(data["values"], dtype=np.float64)
            require(values.shape == (6, len(order), 3, 5) and np.isfinite(values).all() and values.min() >= 0,
                    "Invalid PCR scores")
            block.append(values)
            require(meta["epoch"] == int(np.argmin(meta["history"])) + 1, "Selection mismatch")
            tables["training"].append({
                "fold": fold, "seed": seed, "rows": meta["train_rows"], "validation": meta["holdout_rows"],
                "validation_groups": meta["holdout_groups"], "parameters": meta["parameters"],
                "epochs": len(meta["history"]), "selected_epoch": meta["epoch"], "seconds": meta["seconds"],
                "max_comparison_discrepancy": data["max_mismatch"], "max_feature_discrepancy":
                    info["feature_check"]["max_error"], "feature_check_rows": info["feature_check"]["rows"],
            })
            records.append({"fold": fold, "seed": seed, "sha256": digest(result),
                            "freeze_sha256": digest(frozen), "weights_sha256": digest(weights),
                            "source_sha256": info["script_sha256"], "checkpoint_sha256": info["base_sha256"]})
        names.extend(order)
        scores.append(np.mean(block, axis=0))
    require(len(set(names)) == len(names) == 1363, "Unexpected PCR roster")
    require(len({m["source_sha256"] for m in records}) == 1, "PCR changed across splits")
    draws = cluster_draws(names)
    matrix = np.concatenate(scores, axis=1)
    for scope, conditions in GROUPS.items():
        grouped = matrix[[PRIMARY.index(c) for c in conditions]].mean(axis=0)
        pairs = {("saits", arm): grouped[:, i] for i, arm in enumerate(("original", "monotone", "pcr"))}
        paired_effects("aist", scope, pairs, ["saits"], tables, draws)
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for key, rows in tables.items():
        path = output / f"boundary_pcr_{key}.csv"
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        files[path.name] = {"sha256": digest(path), "rows": len(rows)}
    write_json(output / "boundary_pcr_manifest.json", {
        "plan_sha256": ADDENDUM_SHA, "wheel_sha256": WHEEL_SHA, "aggregation_sha256": digest(Path(__file__)),
        "records": records, "tables": files,
    }, exclusive=True)
    print(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.runs, args.output)
