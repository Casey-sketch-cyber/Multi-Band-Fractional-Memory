"""Calibration and inference for monotone boundary correction of motion gaps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def boundary_samples(positions: torch.Tensor, observed: torch.Tensor):
    """One-step targets and exterior differences at observable velocity junctions.

    This function uses the complete reference and is for calibration only.
    Inputs are [batch, time, joint, coordinate] and [batch, time, joint].
    """
    previous, anchor, following = positions[:, :-2], positions[:, 1:-1], positions[:, 2:]
    before, center, after = observed[:, :-2], observed[:, 1:-1], observed[:, 2:]
    left = before & center & ~after
    right = ~before & center & after
    incoming = torch.where(left[..., None], anchor - previous, anchor - following)
    outgoing = torch.where(left[..., None], following - anchor, previous - anchor)
    return incoming, outgoing, left | right


def edge_multiplicity(observed: torch.Tensor) -> torch.Tensor:
    """Count eligible observed junctions next to each missing point (0, 1 or 2)."""
    eligible = torch.zeros_like(observed, dtype=torch.int8)
    eligible[:, 2:] += observed[:, :-2] & observed[:, 1:-1] & ~observed[:, 2:]
    eligible[:, :-2] += ~observed[:, :-2] & observed[:, 1:-1] & observed[:, 2:]
    return eligible


def correction_basis(prediction: torch.Tensor, values: torch.Tensor, observed: torch.Tensor):
    """Return depth and transport fields b0, b1, using only the allowed input slots."""
    points = torch.where(observed[..., None], values, 0.0)
    hidden = torch.where(observed[..., None], 0.0, prediction)
    frames = observed.shape[1]
    t = torch.arange(frames, device=observed.device).view(1, frames, 1)
    left = torch.where(observed, t, -1).cummax(1).values
    right = torch.where(observed, t, frames).flip(1).cummin(1).values.flip(1)
    has_left, has_right = left >= 0, right < frames
    first, last = left + 1, right - 1
    depth = torch.minimum(torch.where(has_left, t - left, frames),
                          torch.where(has_right, right - t, frames))
    depth = torch.where(has_left | has_right, depth, 0)

    def gather(tensor, index):
        return tensor.gather(1, index.clamp(0, frames - 1)[..., None].expand_as(tensor))

    def proposal(index, step):
        anchor = gather(points, index)
        outer = index - step
        second = observed.gather(1, outer.clamp(0, frames - 1)) & (outer >= 0) & (outer < frames)
        velocity = torch.where(second[..., None], anchor - gather(points, outer), 0.0)
        return anchor - gather(hidden, index + step), velocity

    position_left, speed_left = proposal(left, 1)
    position_right, speed_right = proposal(right, -1)
    fraction = (t - first).to(prediction.dtype) / (last - first).clamp_min(1)
    fraction = torch.where(first == last, 0.5, fraction)
    w_left = torch.where(has_right, 1 - fraction, 1.0) * (has_left & ~observed)
    w_right = torch.where(has_left, fraction, 1.0) * (has_right & ~observed)

    def mix(a, b):
        return w_left[..., None] * a + w_right[..., None] * b

    return depth, mix(position_left, position_right), mix(speed_left, speed_right)


def correct(prediction, values, observed, velocity_factor, gains):
    """Apply a fitted curve. Its first entry is depth 0 and is always zero."""
    depth, position, velocity = correction_basis(prediction, values, observed)
    gains = torch.as_tensor(gains, device=prediction.device, dtype=prediction.dtype)
    delta = gains[depth][..., None] * (position + velocity_factor * velocity)
    return torch.where(observed[..., None], values, prediction + delta)


def norm_majorizer(residual: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients of A*w^2 - B*w bounding the change in the Euclidean norm.

    Residual points from a prediction to its reference. An exactly correct
    prediction contributes its exact linear cost on the nonnegative half-line.
    """
    norms = np.linalg.norm(residual, axis=-1)
    positive = norms > 0
    sq = np.einsum("...j,...j->...", direction, direction)
    dot = np.einsum("...j,...j->...", residual, direction)
    a = np.divide(sq, 2 * norms, out=np.zeros_like(norms), where=positive)
    b = np.divide(dot, norms, out=-np.sqrt(sq), where=positive)
    return a, b


@dataclass
class _Block:
    start: int
    end: int
    quadratic: float
    linear: float
    cap: float

    @property
    def level(self) -> float:
        return min(self.cap, max(0.0, self.linear / (2 * self.quadratic)))


def bounded_antitonic(a: np.ndarray, b: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """Minimize sum(a*x^2 - b*x) for nonincreasing x in [0, caps]."""
    if not (a.ndim == 1 and a.shape == b.shape == caps.shape):
        raise ValueError("Expected one coefficient triple per depth")
    if not np.isfinite([a, b, caps]).all() or (a <= 0).any() or (caps < 0).any():
        raise ValueError("The quadratic weights must be positive and bounds nonnegative")
    blocks = []
    for k, (weight, slope, limit) in enumerate(zip(a, b, caps, strict=True)):
        blocks.append(_Block(k, k + 1, weight, slope, limit))
        while len(blocks) >= 2 and blocks[-2].level < blocks[-1].level:
            right = blocks.pop()
            left = blocks.pop()
            blocks.append(_Block(left.start, right.end, left.quadratic + right.quadratic,
                                 left.linear + right.linear, min(left.cap, right.cap)))
    result = np.empty_like(a, dtype=np.float64)
    for block in blocks:
        result[block.start:block.end] = block.level
    return result


def _scale(a, b):
    return np.clip(np.divide(b, 2 * a, out=np.zeros_like(b), where=a > 0), 0, 1)


def fit_profiles(objective: np.ndarray, protected: np.ndarray) -> dict[str, np.ndarray]:
    """Fit all registered profiles. Column zero is a sentinel for observed points.

    objective: [2, time], protected: [stratum, 2, time], both with A then B.
    """
    if not np.isfinite(objective).all() or not np.isfinite(protected).all():
        raise ValueError("Nonfinite calibration coefficients")
    a, b = objective
    group_a, group_b = protected[:, 0], protected[:, 1]
    limits = np.divide(group_b, group_a, out=np.ones_like(group_b), where=group_a > 0)
    limits[group_b < 0] = 0
    caps = np.clip(limits.min(axis=0), 0, 1)
    # At the first depth with no quadratic support we stop transporting.
    stop = next((i for i in range(1, len(a)) if a[i] <= 0), len(a))
    supported = slice(1, stop)
    caps[stop:] = 0
    caps[0] = 0
    safe = np.zeros_like(a)
    ordered = np.zeros_like(a)
    safe[supported] = bounded_antitonic(a[supported], b[supported], caps[supported])
    ordered[supported] = bounded_antitonic(a[supported], b[supported], np.ones(stop - 1))
    if np.max(group_a * safe**2 - group_b * safe) > 1e-12:
        raise ValueError("A protected stratum violates its calibration bound")
    if np.any(np.cumsum((2 * a * safe**2 - b * safe)[::-1]) > 1e-12):
        raise ValueError("Invalid suffix descent certificate")

    full = np.ones_like(a)
    full[0] = 0
    edge_only = np.zeros_like(a)
    edge_only[1] = 1
    constant = float(_scale(a.sum(), b.sum())) * full
    half_lives = np.arange(1, len(a))[:, None]
    shapes = np.exp2(-np.maximum(np.arange(len(a)) - 1, 0) / half_lives) * full
    shapes = np.vstack((edge_only, shapes, full))
    scales = _scale(shapes**2 @ a, shapes @ b)
    curves = scales[:, None] * shapes
    exponential = curves[np.argmin(curves**2 @ a - curves @ b)]
    return {"monotone": safe, "caps": caps, "ordered": ordered, "independent": _scale(a, b),
            "constant": constant, "full": full, "edge_only": edge_only, "exponential": exponential}
