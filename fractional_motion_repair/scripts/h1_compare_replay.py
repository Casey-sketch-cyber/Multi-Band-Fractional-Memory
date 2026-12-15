"""Compare retained training prefixes without exporting histories, paths or model state."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def difference(a, b):
    return sorted(k for k in set(a) | set(b) if (k not in a or k not in b or a[k] != b[k]))


def compare(previous: Path, replay: Path):
    state = read(previous / "status.json")
    if not (state["state"] == "failed" and len(state["trained"]) == 1 and not state["scored"]):
        raise ValueError("Expected the original halted training job")
    a, b = [read(p / "h1_inputs.json") for p in (previous, replay)]
    if difference(a, b) != ["execution", "source_sha256"] or a["test_set_accessed"]:
        raise ValueError("Differences in the original and replay input grid")
    code = difference(a["source_sha256"], b["source_sha256"])
    if code != ["h1_run.py"]:
        raise ValueError(f"Unexpected source changes {code}")
    records = []
    for seed in (20261201, 20261202, 20261203):
        src, dst = [p / "train" / "patch_transformer_e" / f"seed{seed}" for p in (previous, replay)]
        first, second = [read(p / "training_intent.json") for p in (src, dst)]
        if difference(first, second) != ["inputs_sha256", "started_at_utc"]:
            raise ValueError("Initial parameters, masks, settings or runtime changed")
        new = read(dst / "complete.json")
        histories = [p / "history.json" for p in (src, dst)]
        if new["history"]["sha256"] != digest(histories[1]):
            raise ValueError("Replay history invalid")
        left, right = (read(p)["epochs"] for p in histories)
        if not left or len(left) > len(right) or len(right) != new["trained_epochs"]:
            raise ValueError("Missing training prefix")
        for i, r in enumerate(left):
            if r["epoch"] != i+1 or r["epoch"] != right[i]["epoch"] or r["windows"] != right[i]["windows"]:
                raise ValueError("Epoch or support mismatch")
        finished = (src / "complete.json").is_file()
        log = previous / "logs" / f"training-patch_transformer-e-{seed}.log"
        if not finished and "for gradients from " not in log.read_text(encoding="utf8", errors="replace"):
            raise ValueError("Missing source failure record")
        rows = [(l, r) for l, r in zip(left, right)]
        unequal = [l["epoch"] for l, r in rows if l != r]
        event = new["amp_skips"][0] if new["amp_skips"] else None
        records.append({
            "seed": seed, "previous_completed": finished, "retained_epochs": len(left),
            "previous_failure_epoch": None if finished else len(left)+1,
            "previous_log_sha256": digest(log), "previous_history_sha256": digest(histories[0]),
            "replay_history_sha256": digest(histories[1]), "replay_completed_epochs": len(right),
            "initial_backbone_sha256": first["initial_backbone_sha256"],
            "initial_backbone_and_settings_match": True,
            "history_prefix_identical": not unequal, "first_difference_epoch": unequal[0] if unequal else None,
            "max_absolute_difference": {k: max(abs(l[k]-r[k]) for l, r in rows)
                                        for k in ("train_loss", "val_mpjpe")},
            "replay_first_amp_skip": ({k: event[k] for k in ("epoch", "batch", "scale_before", "scale_after")}
                                      if event else None),
        })
    return {"role": "development_amp_replay", "test_set_accessed": False,
            "original_status_sha256": digest(previous / "status.json"),
            "original_source_sha256": a["source_sha256"]["h1_run.py"],
            "replay_source_sha256": b["source_sha256"]["h1_run.py"],
            "identical_trajectory_reproduction": all(row["history_prefix_identical"] for row in records),
            "prior_results_combined_with_replay": False, "patch_transformer_e": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = compare(args.previous, args.replay)
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        out.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Checked all three retained prefixes. Identical", report["identical_trajectory_reproduction"])
