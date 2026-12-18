"""Verify data dimensions, normalization limits and numbers of analysis windows.

Only aggregate dimensions and digests are saved. The development cache must
contain subjects 1--4 exclusively. No evaluation networks are loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def require(test, reason):
    if not test:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(cache: Path, data: str, rosters: Path):
    with np.load(cache / "metadata.npz", allow_pickle=False) as meta:
        offsets, lengths, names = (meta[k] for k in ("offsets", "lengths", "names"))
        require(len(names) == len(set(names)) == len(lengths) == len(offsets)-1, "Cache index mismatch")
        windows = (lengths + 127)//128
        folds = []
        if data == "lafan":
            ids = meta["subjects"]
            require(len(ids) == len(names) == 64 and set(ids) == {1, 2, 3, 4},
                    "Use the four-subject development cache only")
            for subject in (1, 2, 3, 4):
                tst, cal = ids == subject, ids == subject%4+1
                folds.append([np.flatnonzero(v) for v in (~(cal | tst), cal, tst)])
            joints = 22
        else:
            lookup = {str(name): i for i, name in enumerate(names)}
            for f in range(5):
                registry = json.loads((rosters/f"fold{f}.json").read_text(encoding="utf8"))
                require(not registry["include_ignored"] and registry["fold"] == f, "Invalid AIST++ split")
                folds.append([np.array([lookup[name] for name in registry["sequences"][key]])
                              for key in ("train", "val", "test")])
            joints = 17
    indices = np.concatenate([test for _, _, test in folds])
    n = 1363 if data == "aist" else 64
    require(len(indices) == len(set(indices)) == n, "Evaluation coverage")
    require((lengths[indices] >= 128).all(), "Sequence too short")
    roles = []
    for train, cal, test in folds:
        all_ids = np.concatenate([train, cal, test])
        require(len(all_ids) == n and set(all_ids) == set(indices), "Role overlap or missing sequences")
        roles.append(dict(sequences=[len(v) for v in (train, cal, test)],
                          calibration_windows=int(windows[cal].sum()), evaluation_windows=int(windows[test].sum())))
    require(np.array_equal(offsets, np.r_[0, np.cumsum(lengths)]), "Non-contiguous cache")
    motions = np.load(cache/"motions_f32.npy", allow_pickle=False, mmap_mode="r")
    require(motions.shape == (int(lengths.sum()), joints, 3), "Pose layout mismatch")
    clipped, largest = 0, 0.
    for idx in sorted(indices):
        part = motions[offsets[idx]:offsets[idx]+lengths[idx]]
        require(np.isfinite(part).all(), "Non-finite normalized pose")
        if data == "lafan":
            require(not np.any(part[:, 0]), "Nonzero root")
        norm = np.abs(part)
        largest = max(largest, float(norm.max()))
        if data == "aist":
            require(norm.max() <= 20, "Cache exceeds coordinate safeguards")
            clipped += int(np.count_nonzero(norm == 20))
    return {
        "sequences": n, "frames": int(lengths[indices].sum()), "joints": joints,
        "frames_min_median_max": np.quantile(lengths[indices], [0., .5, 1.]).tolist(),
        "evaluation_windows": int(windows[indices].sum()), "max_absolute_coordinate": largest,
        "coordinates_at_limit": clipped if data == "aist" else None,
        "folds_in_order": roles,
        "cache_sha256": {k: sha(cache/k) for k in ("metadata.npz", "motions_f32.npy")}
    }


if __name__ == "__main__":
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--aist", type=Path, required=True)
    opts.add_argument("--lafan", type=Path, required=True)
    opts.add_argument("--rosters", type=Path)
    opts.add_argument("--output", type=Path)
    args = opts.parse_args()
    rosters = args.rosters or Path(__file__).resolve().parents[2]/"results/revision/splits/primary"
    summary = {k: check(getattr(args, k), k, rosters) for k in ("aist", "lafan")}
    summary.update(role="normalized_input_summary", subject5_accessed=False, script_sha256=sha(Path(__file__)))
    report = json.dumps(summary, indent=2, allow_nan=False)
    print(report)
    if args.output:
        with args.output.open("x", encoding="utf8", newline="\n") as dst:
            dst.write(report+"\n")
