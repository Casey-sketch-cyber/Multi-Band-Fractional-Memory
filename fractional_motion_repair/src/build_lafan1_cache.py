"""Build a development-only LaFAN1 motion cache from Ubisoft's pinned BVH archive."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TextIO

import numpy as np

from skeleton_config import LAFAN1_SKELETON


RELEASE_COMMIT = "94084601bacdf9cc3764b5c73daaeccae6035fac"
ARCHIVE_URL = (
    "https://media.githubusercontent.com/media/ubisoft/ubisoft-laforge-animation-dataset/"
    f"{RELEASE_COMMIT}/lafan1/lafan1.zip"
)
ARCHIVE_SHA256 = "ea918082b500a5d158e9d3aa39039df04cd42e25f5c02fe8f7e88e8e9365a977"
ARCHIVE_BYTES = 144_051_503
RELEASE_SEQUENCE_COUNT = 77
RELEASE_FRAME_COUNT = 496_672
FPS = 30
DEVELOPMENT_SUBJECTS = (1, 2, 3, 4)
HELD_OUT_SUBJECT = 5
SUBJECT_SUFFIX = re.compile(r"_[sS]ubject([1-5])$")
POSITION_CHANNELS = {"Xposition", "Yposition", "Zposition"}
ROTATION_CHANNELS = {"Xrotation", "Yrotation", "Zrotation"}


@dataclass(frozen=True)
class BVHHeader:
    names: tuple[str, ...]
    parents: tuple[int, ...]
    offsets: np.ndarray
    channels: tuple[tuple[str, ...], ...]
    frame_count: int


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_archive(path: Path) -> dict[str, object]:
    size = path.stat().st_size
    if size != ARCHIVE_BYTES:
        raise ValueError(f"Expected the {ARCHIVE_BYTES}-byte official LaFAN1 ZIP, got {size}")
    digest = _file_sha256(path)
    if digest != ARCHIVE_SHA256:
        raise ValueError("LaFAN1 ZIP does not match the pinned Ubisoft release SHA-256")
    return {"source": ARCHIVE_URL, "bytes": size, "sha256": digest, "license": "CC BY-NC-ND 4.0"}


def roster(archive: zipfile.ZipFile) -> dict[str, tuple[int, zipfile.ZipInfo]]:
    """Inventory the ZIP directory only, without opening any BVH members."""
    members = {}
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if member.is_dir() or path.suffix.lower() != ".bvh":
            continue
        name = path.stem
        subject = SUBJECT_SUFFIX.search(name)
        if subject is None or name in members:
            raise ValueError(f"Unexpected or duplicate LaFAN1 sequence: {member.filename}")
        members[name] = (int(subject[1]), member)
    subjects = {subject for subject, _ in members.values()}
    if len(members) != RELEASE_SEQUENCE_COUNT or subjects != {1, 2, 3, 4, 5}:
        raise ValueError(f"Unexpected LaFAN1 roster: {len(members)} sequences, subjects {sorted(subjects)}")
    return members


def read_bvh_header(stream: TextIO) -> BVHHeader:
    hierarchy = []
    for line in stream:
        if line.strip() == "MOTION":
            break
        hierarchy.append(line)
    else:
        raise ValueError("BVH is missing its MOTION section")

    tokens = iter(re.findall(r"[{}]|[^\s{}]+", "".join(hierarchy)))
    names: list[str] = []
    parents: list[int] = []
    offsets: list[list[float]] = []
    channels: list[tuple[str, ...]] = []

    def take() -> str:
        token = next(tokens, None)
        if token is None:
            raise ValueError("Unexpected end of BVH hierarchy")
        return token

    def expect(expected: str) -> None:
        actual = take()
        if actual != expected:
            raise ValueError(f"Expected BVH token {expected}, got {actual}")

    def offset() -> list[float]:
        expect("OFFSET")
        return [float(take()) for _ in range(3)]

    def joint(parent: int) -> None:
        name = take()
        index = len(names)
        names.append(name)
        parents.append(parent)
        expect("{")
        offsets.append(offset())
        expect("CHANNELS")
        channel_count = int(take())
        if channel_count != (6 if parent < 0 else 3):
            raise ValueError(f"Unsupported channel count for {name}: {channel_count}")
        axes = tuple(take() for _ in range(channel_count))
        if (parent < 0 and set(axes[:3]) != POSITION_CHANNELS) or set(axes[-3:]) != ROTATION_CHANNELS:
            raise ValueError(f"Unsupported LaFAN1 channel order for {name}: {axes}")
        channels.append(axes)
        while (kind := take()) != "}":
            if kind == "JOINT":
                joint(index)
            elif kind == "End":
                expect("Site")
                expect("{")
                offset()
                expect("}")
            else:
                raise ValueError(f"Unexpected BVH token: {kind}")

    expect("HIERARCHY")
    expect("ROOT")
    joint(-1)
    if next(tokens, None) is not None:
        raise ValueError("Extra tokens after the BVH skeleton")
    edges = {(parent, child) for child, parent in enumerate(parents) if parent >= 0}
    if (
        tuple(names) != LAFAN1_SKELETON.joint_names
        or edges != set(LAFAN1_SKELETON.edges)
        or parents[LAFAN1_SKELETON.root] != -1
    ):
        raise ValueError("BVH joint order or hierarchy differs from the LaFAN1 skeleton contract")

    frames = re.fullmatch(r"\s*Frames:\s+(\d+)\s*", stream.readline())
    period = re.fullmatch(r"\s*Frame Time:\s+([0-9.eE+-]+)\s*", stream.readline())
    if frames is None or int(frames[1]) <= 0 or period is None:
        raise ValueError("Invalid BVH frame declaration")
    if not np.isclose(float(period[1]), 1 / FPS, rtol=0, atol=1e-5):
        raise ValueError(f"Expected native {FPS} Hz BVH timing, got {period[1]} seconds per frame")
    offsets_array = np.asarray(offsets, dtype=np.float64)
    if not np.isfinite(offsets_array).all():
        raise ValueError("Non-finite BVH joint offsets")
    return BVHHeader(tuple(names), tuple(parents), offsets_array, tuple(channels), int(frames[1]))


def _rotation_matrix(angle_degrees: np.ndarray, axis: int) -> np.ndarray:
    radians = np.deg2rad(angle_degrees)
    cosine, sine = np.cos(radians), np.sin(radians)
    matrices = np.zeros((len(radians), 3, 3), dtype=np.float64)
    matrices[:, axis, axis] = 1.0
    i, j = (axis + 1) % 3, (axis + 2) % 3
    matrices[:, i, i] = matrices[:, j, j] = cosine
    matrices[:, i, j] = -sine
    matrices[:, j, i] = sine
    return matrices


def forward_kinematics(header: BVHHeader, motion: np.ndarray) -> np.ndarray:
    """Compose local rotations in the declared BVH channel order."""
    total_channels = sum(map(len, header.channels))
    if motion.shape != (header.frame_count, total_channels) or not np.isfinite(motion).all():
        raise ValueError("BVH motion rows do not match the frame and channel declarations")
    positions = np.empty((header.frame_count, len(header.names), 3), dtype=np.float64)
    world_rotations = []
    column = 0
    for index, (parent, channels) in enumerate(zip(header.parents, header.channels, strict=True)):
        translation = np.broadcast_to(header.offsets[index], (header.frame_count, 3)).copy()
        local_rotation = np.broadcast_to(np.eye(3), (header.frame_count, 3, 3))
        for channel in channels:
            axis = "XYZ".index(channel[0])
            if channel in POSITION_CHANNELS:
                translation[:, axis] += motion[:, column]
            else:
                local_rotation = local_rotation @ _rotation_matrix(motion[:, column], axis)
            column += 1

        if parent < 0:
            positions[:, index] = translation
            world_rotations.append(local_rotation)
        else:
            parent_rotation = world_rotations[parent]
            positions[:, index] = positions[:, parent] + (parent_rotation @ translation[..., None])[..., 0]
            world_rotations.append(parent_rotation @ local_rotation)
    if not np.isfinite(positions).all():
        raise ValueError("Non-finite BVH forward-kinematics positions")
    return positions


def normalize_positions(header: BVHHeader, positions_cm: np.ndarray) -> tuple[np.ndarray, float, float]:
    edge_parents, edge_children = np.asarray(LAFAN1_SKELETON.edges).T
    rest_lengths = np.linalg.norm(header.offsets[edge_children], axis=-1)
    observed_lengths = np.linalg.norm(positions_cm[:, edge_children] - positions_cm[:, edge_parents], axis=-1)
    max_error = float(np.abs(observed_lengths - rest_lengths).max())
    if not np.allclose(observed_lengths, rest_lengths, rtol=1e-7, atol=1e-6):
        raise ValueError(f"BVH bones vary in length across the sequence, max error {max_error:.6g} cm")

    reference_edges = zip(LAFAN1_SKELETON.reference_chain, LAFAN1_SKELETON.reference_chain[1:])
    edge_lengths = dict(zip(LAFAN1_SKELETON.edges, rest_lengths, strict=True))
    scale_cm = float(sum(edge_lengths[edge] for edge in reference_edges))
    if not np.isfinite(scale_cm) or scale_cm <= 0:
        raise ValueError(f"Invalid LaFAN1 hips-to-head scale: {scale_cm}")
    centered = positions_cm - positions_cm[:, LAFAN1_SKELETON.root : LAFAN1_SKELETON.root + 1]
    return (centered / scale_cm).astype(np.float32), scale_cm, max_error


def build_development_cache(archive_path: Path, output_dir: Path) -> dict[str, object]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing LaFAN1 cache: {output_dir}")
    source = verify_archive(archive_path)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(
        prefix=".lafan1-cache-", dir=output_dir.parent
    ) as temporary:
        manifest = roster(archive)
        selected = [
            (name, subject, member)
            for name, (subject, member) in sorted(manifest.items())
            if subject in DEVELOPMENT_SUBJECTS
        ]
        stage = Path(temporary)
        headers = []
        for name, _, member in selected:
            try:
                with io.TextIOWrapper(archive.open(member), encoding="ascii") as stream:
                    headers.append(read_bvh_header(stream))
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error

        lengths = np.asarray([header.frame_count for header in headers], dtype=np.int32)
        offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
        frame_count = int(offsets[-1])
        motion_shape = (frame_count, LAFAN1_SKELETON.joint_count, 3)
        motions = np.lib.format.open_memmap(stage / "motions_f32.npy", mode="w+", dtype=np.float32, shape=motion_shape)
        scales = np.empty(len(selected), dtype=np.float64)
        max_bone_error_cm = 0.0
        try:
            for index, ((name, _, member), header) in enumerate(zip(selected, headers, strict=True)):
                try:
                    with io.TextIOWrapper(archive.open(member), encoding="ascii") as stream:
                        read_bvh_header(stream)
                        channels = np.loadtxt(stream, dtype=np.float64, ndmin=2)
                    poses_cm = forward_kinematics(header, channels)
                    normalized, scales[index], error_cm = normalize_positions(header, poses_cm)
                    motions[offsets[index] : offsets[index + 1]] = normalized
                    max_bone_error_cm = max(max_bone_error_cm, error_cm)
                except ValueError as error:
                    raise ValueError(f"{name}: {error}") from error
            motions.flush()
        finally:
            del motions

        np.savez_compressed(
            stage / "metadata.npz",
            names=np.asarray([name for name, _, _ in selected], dtype="U"),
            lengths=lengths,
            offsets=offsets,
            scales=scales,
            subjects=np.asarray([subject for _, subject, _ in selected], dtype=np.int8),
        )
        summary = {
            "archive": source,
            "release_sequences_verified_from_zip_directory": len(manifest),
            "release_frames_reported_by_ubisoft": RELEASE_FRAME_COUNT,
            "complete_release_frame_count_verified": False,
            "processed_subjects": list(DEVELOPMENT_SUBJECTS),
            "held_out_subject": HELD_OUT_SUBJECT,
            "held_out_sequences_from_zip_directory": len(manifest) - len(selected),
            "test_set_accessed": False,
            "sequences": len(selected),
            "total_frames": frame_count,
            "fps": FPS,
            "motion_shape": list(motion_shape),
            "joint_names": list(LAFAN1_SKELETON.joint_names),
            "scale_unit": "cm",
            "normalization": "per-frame hips centering and division by the skeletal hips-to-head chain length",
            "max_bone_length_error_cm": max_bone_error_cm,
            "output_sha256": {
                name: _file_sha256(stage / name) for name in ("motions_f32.npy", "metadata.npz")
            },
        }
        (stage / "cache_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        os.rename(stage, output_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_development_cache(args.archive, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
