"""Finish H1 validation after a documented CUDA failure before the first cell.

Run this wrapper with the exact h1_run sources on PYTHONPATH and ONE visible
A6000. It never alters the original supervisor state, training or old cells.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
from itertools import product
from pathlib import Path

import torch

import h1_run as h1
import h1_screen as screen

INPUTS = "9755dc3440373d9bafec9d58be5f56c9b593863b808d3bfb0e902790711feb42"
SCORER = "d78786e526edbf0c099da0ead467c660d19c0660bb6c82fe200f208a911e58bf"
RUNNER = "99b105bed5fc62ea1b8a73a86b4461781003608eeec4499e20b3bf3cbd479afa"
FAIL_LOG = "650b36ba0a2280d8de2c7dc97776f236b9ca78dfd8540f8eb2a8ea52f9b27401"
INTERRUPTED = ("patch_transformer_e", 20261202)


def require(test, name):
    if not test:
        raise RuntimeError(name)


def receipts(directory, completed):
    wanted = {f"{model}-{seed}-{condition}{suffix}"
              for model, seed in completed for condition in screen.CONDITIONS
              for suffix in (".json", ".intent.json")}
    files = {p.name: h1.digest(p) for p in directory.glob("*.json")}
    require(set(files) == wanted, "Unexpected intent, failure or receipt")
    return files


def tree_hash(files):
    data = "".join(f"{v}  {k}\n" for k, v in sorted(files.items()))
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def check(args):
    out = args.output
    failure = out / "logs" / "validation-patch_transformer_e-20261202.log"
    require(h1.digest(failure) == FAIL_LOG and "CUDA error: out of memory" in failure.read_text()
            and "build_h1_model(backbone, arm).to(device)" in failure.read_text(), "Wrong CUDA failure")
    require(h1.digest(out / "h1_inputs.json") == INPUTS and
            h1.digest(Path(h1.__file__)) == RUNNER and h1.digest(Path(screen.__file__)) == SCORER,
            "Different sources or inputs")
    state = h1.read_json(out / "status.json")
    require(state["stage"] == "validation" and state["state"] == "failed"
            and state["requires_review"] and not state["test_set_accessed"] and
            state["analysis_role"] == "development", "Supervisor has not stopped at the intended fault")
    require(len(state["trained"]) == 12 and set(map(tuple, state["trained"])) ==
            set(product(h1.METHODS, h1.ARMS, h1.TRAINING_SEEDS)), "Training grid incomplete")
    candidates = [f"{m}_{a}" for m, a in product(h1.METHODS, h1.ARMS)]
    full = list(product((*h1.METHODS, "ecb_tgl", *candidates), h1.TRAINING_SEEDS))
    completed = full[:full.index(INTERRUPTED)]
    require(len(completed) == 10 and sorted(completed) == sorted(map(tuple, state["scored"])),
            "Expected exactly ten scored models")
    files = receipts(out / "validation" / "cells", completed)
    require(not (out / "publication").exists(), "Already published")
    return full, completed, files


def recover(args):
    out = args.output
    full, completed, files = check(args)
    status = out / "status.json"
    old = {
        "analysis_role": "development", "test_set_accessed": False, "fold": 0,
        "stage": "validation", "cause": "cuda_oom_before_first_cell_at_model_load",
        "interrupted_model": list(INTERRUPTED), "interrupted_cell_intents": 0,
        "original_status_sha256": h1.digest(status), "initial_log_sha256": FAIL_LOG,
        "input_manifest_sha256": INPUTS, "runner_sha256": RUNNER, "scorer_sha256": SCORER,
        "wrapper_sha256": h1.digest(Path(__file__)), "preserved_cells": len(files)//2,
        "preserved_files_sha256": tree_hash(files), "remaining_models": full[len(completed):],
        "mode": "serial_single_process_reseed_before_each_model", "started_at_utc": h1.now(),
    }
    require(torch.cuda.device_count() == 1, "Exactly one visible GPU required")
    h1.checked_inputs(args)
    h1.probe(args)
    require(h1.digest(status) == old["original_status_sha256"] and check(args)[-1] == files,
            "Supervisor or output changed during preflight")
    h1.write_json(out / "recovery.intent.json", old, exclusive=True)
    for method, seed in old["remaining_models"]:
        print(h1.now(), "starting validation", method, seed, flush=True)
        args.method, args.seed = method, seed
        h1.score(args)
        torch.cuda.synchronize()
        gc.collect()
        completed.append((method, seed))
        cells = receipts(out / "validation" / "cells", completed)
        require(all(cells[k] == v for k, v in files.items()), "An old cell changed")
        print(h1.now(), len(cells)//2, "completed cells", flush=True)
    require(completed == full and len(cells) == 420 and h1.digest(status) == old["original_status_sha256"],
            "Incomplete grid or changed failure record")
    h1.publish(args)
    public = out / "publication"
    manifest = public / "h1_screen_manifest_post_hoc.json"
    summary = h1.read_json(manifest)["validation_summary"]
    require(summary["screen_completed_cells"] == 210 and not summary["test_set_accessed"], "Bad publication")
    h1.write_json(public / "h1_screen_recovery_post_hoc.json", {
        **old, "state": "completed", "completed_at_utc": h1.now(), "completed_cells": len(cells)//2,
        "completed_models": len(full), "scored_in_recovery": len(old["remaining_models"])*10,
        "recovery_intent_sha256": h1.digest(out / "recovery.intent.json"),
        "combined_files_sha256": tree_hash(cells), "published_manifest_sha256": h1.digest(manifest),
        "preserved_receipts_unchanged": True, "prior_run_reviewed_by": "executing_agent",
    }, exclusive=True)
    print(h1.now(), "H1 validation recovery completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("d1b-freeze", "c-freeze", "g4-inputs", "output"):
        parser.add_argument("--"+name, type=lambda p: Path(p).resolve(), required=True)
    config = parser.parse_args()
    with h1.pypots_run_cache(config.output):
        recover(config)
