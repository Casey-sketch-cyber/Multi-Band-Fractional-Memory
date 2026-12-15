"""Recompute the H1 choice, selected epochs and kernel statistics from the released tables."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

SEEDS = ("20261201", "20261202", "20261203")
REFERENCES = ("patch_transformer", "saits", "ecb_tgl")
CANDIDATES = ("patch_transformer_e", "saits_e", "patch_transformer_eb", "saits_eb")
METRICS = ("mpjpe_window_mean", "endpoint_velocity_jump_error")
TASKS = {"L": ("limb60", "limb72", "limb84", "limb96"), "W": ("temporal32", "temporal48")}
MASKS = ("limb24", "limb36", "limb48", *TASKS["L"], *TASKS["W"], "mixed")


def check(ok, name):
    if not ok:
        raise ValueError(name)


def same(a, b, tol=1e-12):
    check(math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol), f"Mismatched {a}, {b}")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def recheck(directory):
    manifest = directory / "h1_screen_manifest_post_hoc.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    val = data["validation_summary"]
    check(not data["test_set_accessed"] and not val["test_set_accessed"] and data["fold"] == 0,
          "Unexpected split")
    check(data["execution"]["kind"] == "development_amp_replay", "Unexpected run type")
    check(len(val["screen_cell_receipt_sha256"]) == val["screen_completed_cells"] == 210, "Missing cells")
    check(len(val["screen_checkpoint_sha256_by_method_seed"]) == 21, "Missing predictors")
    check(data["window_order_sha256"] == val["validation_window_order_sha256"], "Grid mismatch")
    rec = json.loads((directory / "h1_screen_recovery_post_hoc.json").read_text(encoding="utf-8"))
    check(rec["state"] == "completed" and rec["analysis_role"] == "development"
          and rec["fold"] == 0 and not rec["test_set_accessed"] and rec["preserved_receipts_unchanged"]
          and rec["preserved_cells"] == 100 and rec["scored_in_recovery"] == 110
          and rec["completed_cells"] == 210 and rec["completed_models"] == 21
          and rec["interrupted_cell_intents"] == 0, "Incorrect validation recovery")
    check(rec["published_manifest_sha256"] == sha(manifest), "Published manifest changed")
    check(rec["wrapper_sha256"] == hashlib.sha256(
          Path(__file__).with_name("recover_h1_validation.py").read_bytes().replace(b"\r\n", b"\n")
          ).hexdigest(), "Recovery wrapper changed")
    expected_cells = {f"{m}-{s}-{mask}.json" for m, s, mask in product(
        (*REFERENCES, *CANDIDATES), SEEDS, MASKS)}
    check(set(val["screen_cell_receipt_sha256"]) == expected_cells, "Different cell identities")
    expected_tail = [[m, int(s)] for m, s in product(
        ("patch_transformer_e", "patch_transformer_eb", "saits_e", "saits_eb"), SEEDS)][1:]
    check(rec["remaining_models"] == expected_tail and rec["interrupted_model"] == expected_tail[0],
          "Different recovery grid")
    results = directory / "h1_screen_post_hoc.csv"
    check(sha(results) == val["screen_output_sha256"][results.name], "Score file changed")
    scores = {}
    support = {}
    for record in rows(results):
        m, s, g, k = (record[n] for n in ("method", "seed", "scope", "metric"))
        check(record["analysis_role"] == "development" and record["test_set_accessed"] == "False"
              and record["fold"] == "0" and record["validation_sequences"] == "150", "Unexpected cell")
        check(int(record["window_evaluations"]) == 938 * len(TASKS.get(g, [g])) * (3 if s == "pooled" else 1),
              "Window count mismatch")
        n = int(record["support_evaluations"])
        check(n == support.setdefault((g, k, s), n) and n > 0, "Unpaired support")
        x = float(record["value"])
        check(math.isfinite(x) and x >= 0 and (m, s, g, k) not in scores, "Invalid score")
        scores[m, s, g, k] = x
    methods = (*REFERENCES, *CANDIDATES)
    check(len(scores) == val["screen_rows"] == 672, "Missing summaries")
    for m, g, k in product(methods, (*TASKS, *MASKS), METRICS):
        same(scores[m, "pooled", g, k], fmean(scores[m, s, g, k] for s in SEEDS))
        same(support[g, k, "pooled"], sum(support[g, k, s] for s in SEEDS))
        if g in TASKS:
            for s in (*SEEDS, "pooled"):
                same(scores[m, s, g, k], fmean(scores[m, s, c, k] for c in TASKS[g]))
                same(support[g, k, s], sum(support[c, k, s] for c in TASKS[g]))
    eligibility, obj = {}, {}
    for m in methods:
        obj[m] = fmean(scores[m, "pooled", scope, METRICS[0]] for scope in TASKS)
        if m in CANDIDATES:
            parent = m.rsplit("_", 1)[0]
            eligibility[m] = {g: scores[m, "pooled", g, METRICS[1]] <= scores[parent, "pooled", g, METRICS[1]]
                              for g in TASKS}
    accepted = [m for m in CANDIDATES if all(eligibility[m].values())]
    winner = min(accepted, key=obj.get) if accepted else None
    better = {m: obj[winner] < obj[m] for m in REFERENCES} if winner else {}
    go = bool(better) and all(better.values())
    gate = val["screen_gate"]
    check(winner == gate["selected_method"] and eligibility == gate["EVJ_eligibility"]
          and better == gate["beats_reference"] and ("go" if go else "no_go") == gate["decision"], "Gate mismatch")
    for m in methods:
        same(obj[m], gate["objective_S"][m])
    train = directory / "h1_screen_training_post_hoc.csv"
    histories = rows(train)
    check(sha(train) == data["trajectory_sha256"] and len(histories) == data["trajectory_rows"],
          "History changed")
    epochs = defaultdict(lambda: defaultdict(list))
    for r in histories:
        epochs[r["method"], r["arm"], r["seed"]][int(r["epoch"])].append(r)
    check(set(epochs) == set(product(REFERENCES[:2], ("e", "eb"), SEEDS)), "Training grid mismatch")
    check(len(data["training_runs"]) == 12, "Training receipts")
    seen, latest, starts, skips = set(), [], {}, 0
    for record in data["training_runs"]:
        m, arm, seed = record["method"], record["arm"], str(record["seed"])
        key = m, arm, seed
        check(key not in seen, "Duplicate training")
        seen.add(key)
        initial = record["initial_backbone_sha256"]
        check(starts.setdefault((m, seed), initial) == initial, "Initial backbone changed")
        path = epochs[key]
        length = record["trained_epochs"]
        check(set(path) == set(range(length+1)) and 1 <= length <= 300, "Incomplete epoch sequence")
        best, pick = math.inf, 0
        for e in range(length+1):
            group = path[e]
            check(len(group) == (1 if arm == "e" else 3), "Wrong number of bands")
            if e:
                values = {float(r["val_mpjpe"]) for r in group}
                check(len(values) == 1 and math.isfinite(min(values)), "Nonfinite validation score")
                value = min(values)
                if value < best - 1e-6:
                    best, pick = value, e
                check(e == length or e-pick < 10, "Early stopping mismatch")
            if arm == "eb":
                for row in group:
                    rate = float(row["lambda"])
                    weight = [math.exp(-i*rate) for i in range(6)]
                    same(row["mean_lag_frames"], sum(i*w for i, w in enumerate(weight))/sum(weight), 1e-6)
                    same(row["last_tap_weight"], weight[-1]/sum(weight), 1e-7)
        same(best, record["selected_val_mpjpe"])
        check(pick == record["selected_epoch"] and (length == 300 or length-pick == 10), "Epoch mismatch")
        for event in record["amp_skips"]:
            check(event["gradient_tensors"] and 0 < event["scale_after"] < event["scale_before"], "Invalid skip")
            skips += 1
        for band in record["selected_bands"]:
            row = next(r for r in path[pick] if int(r["band"]) == band["band"])
            for field in ("lambda", "mean_lag_frames", "last_tap_weight", "effective_support_frames"):
                same(band[field], row[field])
            latest.append(band)
    check(len(latest) == 18, "Expected three bands for six EB models")
    return {"checked_training_runs": len(seen), "amp_skips": skips, "screen_rows": len(scores),
            "recorded_epochs": sum(len(x)-1 for x in epochs.values()), "selected_bands": len(latest),
            "max_last_tap_weight": max(x["last_tap_weight"] for x in latest),
            "max_mean_lag_frames": max(x["mean_lag_frames"] for x in latest),
            "selected_method": winner, "decision": gate["decision"], "objective_S": obj,
            "EVJ_eligibility": eligibility, "beats_reference": better}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=Path(__file__).resolve().parents[1] / "results/revision")
    options = parser.parse_args()
    print(json.dumps(recheck(options.tables), indent=2))
