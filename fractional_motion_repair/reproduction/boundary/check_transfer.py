"""Tabulate how often a fixed correction raises regional error after transfer.

These are repeated descriptive comparisons within development data. They
are not independent trials and are not exact-depth calibration strata.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from itertools import product
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "results/revision"
ARMS = ("observed_bridge", "full", "edge_only", "constant", "exponential", "independent",
        "ordered", "zero_speed", "monotone")
MODELS = {"aist": ("saits", "patch_transformer", "bigru", "transformer"),
          "lafan": ("saits", "patch_transformer")}
SEEDS = ("20261201", "20261202", "20261203")
BINS = ("depth_1", "depth_2", "depth_3_4", "depth_5_8", "depth_9_16", "depth_17_plus")
TOL = 1e-11


def counts(changes, tol=TOL):
    unsupported = sum(x is None for x in changes)
    n = len(changes)-unsupported
    higher = sum(x is not None and x > tol for x in changes)
    lower = sum(x is not None and x < -tol for x in changes)
    return {"available": n, "increased": higher, "unchanged": n-higher-lower,
            "decreased": lower, "unsupported": unsupported}


def generate(root):
    manifest = json.loads((root/"boundary_manifest.json").read_text(encoding="utf8"))
    split = root/"boundary_splits.csv"
    if hashlib.sha256(split.read_bytes()).hexdigest() != manifest["tables"][split.name]["sha256"]:
        raise ValueError("Split table differs from the manifest")
    table = {}
    with split.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            if row["backbone"] == "interpolation":
                continue
            key = tuple(row[k] for k in ("dataset","backbone","scope","fold","seed","arm"))
            if key in table:
                raise ValueError("Duplicate split cell")
            table[key] = row
    if len(table) != 84*2*(len(ARMS)+1):
        raise ValueError("Wrong number of rows")
    columns = ("dataset","backbone","scope","arm","region","available","increased",
               "unchanged","decreased","unsupported")
    result = io.StringIO(newline="")
    writer = csv.DictWriter(result, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for data, models in MODELS.items():
        folds = range(5) if data == "aist" else range(1, 5)
        for model, task, arm in product(models, ("L", "W"), ARMS):
            values = {v:[] for v in (*BINS, "junction")}
            for f, seed in product(folds, SEEDS):
                key = (data,model,task,str(f),seed)
                base, new = table[key+("original",)], table[key+(arm,)]
                if base["n"] != new["n"]:
                    raise ValueError("Split size mismatch")
                for k in values:
                    a, b = base[k], new[k]
                    if bool(a) != bool(b):
                        raise ValueError("Unpaired support")
                    if not a:
                        values[k].append(None)
                        continue
                    diff = float(b)-float(a)
                    if not math.isfinite(diff):
                        raise ValueError("Invalid loss")
                    values[k].append(diff)
            values["all_depth_bins"] = [x for v in BINS for x in values[v]]
            for name, changes in values.items():
                writer.writerow(dict(dataset=data, backbone=model, scope=task, arm=arm,
                                     region=name, **counts(changes)))
    return result.getvalue().encode("utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, help="Default: compare with the released table")
    cfg = parser.parse_args()
    content = generate(cfg.data)
    if cfg.output:
        with cfg.output.open("xb") as out:
            out.write(content)
    elif (cfg.data/"boundary_transfer.csv").read_bytes() != content:
        raise ValueError("Published counts disagree")
    print("Regional comparisons verified", content.count(b"\n")-1, hashlib.sha256(content).hexdigest())
