"""Collect path-free training evidence for the 60 pre-existing AIST++ checkpoints.

This provenance step needs the original archive. Independent fits are handled by
reproduce_boundary.py and write their own training_complete.json records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path

ARCHIVE_SHA = "f7b002cf8b8252c711898c759eeefa3218b051fb027e415354373150a4f8e994"
MODELS = ("saits", "patch_transformer", "bigru", "transformer")
SEEDS = (20261201, 20261202, 20261203)


def require(ok, name):
    if not ok:
        raise ValueError(name)


def sha(path):
    out = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            out.update(chunk)
    return out.hexdigest()


def read(record):
    file = Path(record["path"])
    require(sha(file) == record["sha256"], f"Changed {file.name}")
    return json.loads(file.read_text(encoding="utf-8"))


def verify(freeze):
    require(sha(freeze) == ARCHIVE_SHA, "Unexpected source archive")
    archive = json.loads(freeze.read_text(encoding="utf-8"))
    cache = Path(archive["raw_cache_dir"])
    require(archive["models_frozen"] and len(archive["runs"]) == 15, "Unexpected grid")
    roster = {(row["fold"], row["seed"]): row for row in archive["runs"]}
    hashes = {k: sha(cache / k) for k in ("metadata.npz", "motions_f32.npy")}
    require(hashes["metadata.npz"] == archive["metadata"]["sha256"], "Changed metadata")
    hashes["ignore_list.txt"] = sha(Path(archive["ignore_list"]["path"]))
    require(hashes["ignore_list.txt"] == archive["ignore_list"]["sha256"], "Changed exclusion list")
    rows = []
    for f, m, s in product(range(5), MODELS, SEEDS):
        run = roster[f, s]
        predictor = run["methods"][m]
        files = {Path(k["path"]).name: k for k in predictor["evidence"]}
        require(read(files["revision_split_manifest.json"]) == run["split"], "Training roster mismatch")
        receipt = read(files["training_complete.json"])
        training = read(files[m + "_training_manifest.json"])
        record = receipt["methods"][m]
        require(not receipt["test_set_accessed"] and not training["test_set_accessed"]
                and (f, s) == (receipt["fold"], receipt["seed"]) == (training["fold"], training["seed"]),
                "Unexpected training partition")
        require(all(record[k] == predictor[k] for k in record), "Training release mismatch")
        require(sha(Path(record["checkpoint"]["path"])) == record["checkpoint"]["sha256"], "Weights changed")
        cfg = receipt["config"]
        require(cfg == training["config"] and cfg["seed"] == s and cfg["frames"] == 128
                and cfg["batch_size"] == 16 and cfg["learning_rate"] == 3e-4 and cfg["epochs"] == 300
                and cfg["weight_decay"] == 1e-4 and receipt["amp"] and receipt["patience"] == 10
                and training["validation_condition"] == "mixed" and training["validation_mask_seed"] == s+1000
                and receipt["training_runtime"]["device_name"] == "NVIDIA RTX A6000", "Training settings")
        history = files["saits_history_state.json" if m == "saits" else m+"_history.json"]
        require(history["sha256"] == record["history_sha256"], "History hash")
        values = read(history)
        if m == "saits":
            values = values["history"]
        best, selected = math.inf, 0
        for e, point in enumerate(values, 1):
            require(e == point["epoch"] and math.isfinite(point["train_loss"]) and math.isfinite(point["val_mpjpe"]),
                    "Invalid epoch")
            if point["val_mpjpe"] < best - 1e-6:
                best, selected = point["val_mpjpe"], e
            require(e == len(values) or e-selected < 10, "Continued beyond patience")
        require(len(values) == record["trained_epochs"] <= 300 and selected == record["selected_epoch"]
                and (len(values) == 300 or len(values)-selected == 10) and best == record["inner_val_mpjpe"],
                "Selection mismatch")
        rows.append({"fold": f, "backbone": m, "seed": s, "trained_epochs": len(values),
                     "selected_epoch": selected, "selection_mpjpe": best,
                     "history_sha256": record["history_sha256"], "checkpoint_sha256": record["checkpoint"]["sha256"],
                     "receipt_sha256": files["training_complete.json"]["sha256"]})
    require(len({r["checkpoint_sha256"] for r in rows}) == 60, "Repeated checkpoint")
    return {"scope": "archived_aist_training", "archive_sha256": ARCHIVE_SHA,
            "cache_sha256": hashes, "epochs_checked": sum(r["trained_epochs"] for r in rows),
            "training_device": "NVIDIA RTX A6000", "training_receipts": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("freeze", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    data = verify(args.freeze)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(data, indent=2, allow_nan=False)+"\n")
    print("Passed", len(data["training_receipts"]), "AIST++ checkpoints,", data["epochs_checked"], "epochs")
