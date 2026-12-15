"""Verify training histories without loading a model, raw motion or predictions."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

SEEDS = (20261201, 20261202, 20261203)


def check(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def selection(history, limit, tolerance):
    """Replay the first stopping time. Equality does not count as a decrease."""
    check(0 < len(history) <= limit, "Bad epoch count")
    best = math.inf
    chosen = 0
    for idx, value in enumerate(history, 1):
        check(math.isfinite(value) and value >= 0., "Invalid validation loss")
        if value < best-tolerance:
            best, chosen = value, idx
        if idx-chosen == 10:
            check(idx == len(history), "Continued after early stopping")
    check(len(history) == limit or len(history)-chosen == 10, "Premature termination")
    return chosen


def lafan(folder, fold, method, seed):
    receipt = read(folder/"receipt.json")
    for key, file in (("intent","intent.json"), ("checkpoint","best.pt"), ("history","history.json")):
        check(sha(folder/file) == receipt[key]["sha256"], "Training file changed")
    run, log = read(folder/"intent.json"), read(folder/"history.json")
    check((run["model"],run["config"]["seed"],run["held_out_development_subject"],
           run["calibration_subject"], run["subject5_accessed"]) == (method,seed,fold,fold%4+1,False),
          "Unexpected model or subject")
    check((run["config"]["epochs"],run["config"]["batch_size"]) == (300,16), "Training settings")
    check(run["train_windows"] == [28,33,36,31][fold-1]*32, "Wrong training size")
    rows, skips = log["epochs"], log["amp_skips"]
    n, batches = len(rows), math.ceil(run["train_windows"]/16)
    selected = selection([r["val_mpjpe"] for r in rows], 300, 1e-6)
    check((n,selected,len(skips)) == (receipt["epochs"],receipt["selected_epoch"],receipt["amp_skips"]),
          "Different selected model or history length")
    check(len({(e,k) for e,k,_,_ in skips}) == len(skips) and all(
        1 <= e <= n and 1 <= k <= batches and math.isfinite(a) and 0 < b < a
        for e,k,a,b in skips), "Invalid precision-scaling record")
    by_epoch = Counter(e for e,_,_,_ in skips)
    for idx, r in enumerate(rows, 1):
        check(r["epoch"] == idx and math.isfinite(r["train_loss"]) and r["train_loss"] >= 0 and
              r["updates"] > 0 and r["updates"] + by_epoch[idx] == batches, "Inconsistent training steps")
    return dict(fold=fold, backbone=method, seed=seed, epochs=n, selected_epoch=selected,
                amp_skips=len(skips), updates=n*batches-len(skips),
                history_sha256=receipt["history"]["sha256"], checkpoint_sha256=receipt["checkpoint"]["sha256"])


def pcr(folder, fold, seed):
    key = f"saits-{seed}"
    logged = read(folder/(key+".json"))
    digest = read(folder/"frozen.json")["fits"][key]["sha256"]
    check(sha(folder/(key+".json")) == digest, "PCR history changed")
    check((logged["binding"]["fold"],logged["binding"]["seed"]) == (fold,seed), "PCR identity")
    check(sha(folder/(key+".pt")) == logged["weights"]["sha256"], "PCR parameters changed")
    selected = selection(logged["history"], 100, 0.)
    check(selected == logged["epoch"], "PCR selection")
    return dict(fold=fold, seed=seed, epochs=len(logged["history"]), selected_epoch=selected,
                fit_sha256=digest, weights_sha256=logged["weights"]["sha256"])


def run(root, partial):
    first, second = [], []
    for f in range(1,5):
        for m in ("saits","patch_transformer"):
            for seed in SEEDS:
                folder = root/"lafan"/f"fold{f}"/"models"/f"{m}-{seed}"
                if partial and not (folder/"receipt.json").exists():
                    continue
                first.append(lafan(folder,f,m,seed))
    for f in range(5):
        folder = root/"pcr"/f"fold{f}"
        if partial and not (folder/"frozen.json").exists():
            continue
        for seed in SEEDS:
            second.append(pcr(folder,f,seed))
    return dict(role="training_history_reconstruction", script_sha256=sha(Path(__file__)),
                lafan=first, pcr=second, subject5_accessed=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, required=True)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--partial", action="store_true", help="Check only completed fits, without writing")
    group.add_argument("--output", type=Path, help="Exclusive destination for the final report")
    args = cli.parse_args()
    report = run(args.runs, args.partial)
    for k in ("lafan","pcr"):
        rows = report[k]
        print(k, "fits",len(rows),"epochs",sum(r["epochs"] for r in rows),
              "AMP skips",sum(r.get("amp_skips",0) for r in rows))
    if args.output:
        with args.output.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
