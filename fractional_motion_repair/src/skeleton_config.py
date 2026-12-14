"""Joint layouts used by motion completion and cache preparation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Skeleton:
    name: str
    joint_names: tuple[str, ...]
    edges: tuple[tuple[int, int], ...]
    limb_groups: tuple[tuple[int, ...], ...]
    body_parts: tuple[tuple[int, ...], ...]
    root: int | None
    reference_chain: tuple[int, ...] = ()
    center_joints: tuple[int, ...] = ()
    scale_joints: tuple[int, ...] = ()

    @property
    def joint_count(self) -> int:
        return len(self.joint_names)


AIST_SKELETON = Skeleton(
    name="aist_coco17",
    joint_names=(
        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle",
    ),
    edges=(
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6),
    ),
    limb_groups=(
        (5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16),
        (5, 6, 7, 8, 9, 10), (11, 12, 13, 14, 15, 16),
    ),
    body_parts=(
        (0, 1, 2, 3, 4), (5, 6, 11, 12), (7, 9), (8, 10), (13, 15), (14, 16),
    ),
    root=None,  # AIST++ uses a virtual root at the midpoint of both hips.
    center_joints=(11, 12),
    scale_joints=(5, 6),
)

LAFAN1_SKELETON = Skeleton(
    name="lafan1_bvh22",
    joint_names=(
        "Hips", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToe",
        "RightUpLeg", "RightLeg", "RightFoot", "RightToe",
        "Spine", "Spine1", "Spine2", "Neck", "Head",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    ),
    edges=(
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12), (12, 13),
        (11, 14), (14, 15), (15, 16), (16, 17),
        (11, 18), (18, 19), (19, 20), (20, 21),
    ),
    limb_groups=(
        (14, 15, 16, 17), (18, 19, 20, 21), (1, 2, 3, 4), (5, 6, 7, 8),
        (14, 15, 16, 17, 18, 19, 20, 21), (1, 2, 3, 4, 5, 6, 7, 8),
    ),
    body_parts=(
        (12, 13), (0, 9, 10, 11, 1, 5, 14, 18),
        (15, 16, 17), (19, 20, 21), (2, 3, 4), (6, 7, 8),
    ),
    root=0,
    reference_chain=(0, 9, 10, 11, 12, 13),
)


def skeleton_for_joints(joints: int) -> Skeleton:
    """Use the registered BVH layout for 22 joints and the legacy COCO default otherwise."""
    return LAFAN1_SKELETON if joints == LAFAN1_SKELETON.joint_count else AIST_SKELETON
