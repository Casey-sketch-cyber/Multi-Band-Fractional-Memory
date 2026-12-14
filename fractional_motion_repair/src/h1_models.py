"""H1 trainable endpoint projection and short boundary features."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn
from torch.nn import functional as F

from external_baselines import SAITS_CONFIG, SaitsCompletion, _masked_mae
from fractional_models import masked_bidirectional_context
from g3_k4l import matched_decay
from g4_projection import project
from pilot import PatchTransformerCompletion, PilotConfig, completion_loss, linear_interpolate


TARGET_LAGS = (0.04, 0.20, 0.52)
KERNEL_TAPS = 6
SUPPORT_THRESHOLD = 1e-6
FEATURES_PER_JOINT = 9

# Each augmented projection consumes one feature tensor in the native
# backbone's existing embedding order. A context keeps calls independent.
_BOUNDARY_INPUTS: ContextVar[Iterator[torch.Tensor]] = ContextVar("h1_boundary_inputs")


@contextmanager
def _embedding_inputs(inputs: Iterator[torch.Tensor]) -> Iterator[None]:
    token = _BOUNDARY_INPUTS.set(inputs)
    try:
        yield
        if next(inputs, None) is not None:
            raise RuntimeError("H1 backbone did not use all registered boundary inputs")
    finally:
        _BOUNDARY_INPUTS.reset(token)


class _ExtendedProjection(nn.Module):
    def __init__(self, original: nn.Linear, extra_columns: int) -> None:
        super().__init__()
        self.weight = original.weight
        self.bias = original.bias
        self.boundary_weight = nn.Parameter(original.weight.new_zeros(original.out_features, extra_columns))

    def forward(self, original: torch.Tensor) -> torch.Tensor:
        boundary = next(_BOUNDARY_INPUTS.get(), None)
        if boundary is None:
            raise RuntimeError("H1 backbone consumed more boundary inputs than registered")
        # The two products are the column blocks of the same augmented linear
        # map. Keeping the original product shape preserves its FP32 result
        # and initialization exactly while allowing gradients to the new columns.
        return F.linear(original, self.weight, self.bias) + F.linear(boundary, self.boundary_weight)


class H1Completion(nn.Module):
    def __init__(self, method: str, arm: str, frames: int) -> None:
        super().__init__()
        if method not in {"patch_transformer", "saits"} or arm not in {"e", "eb"}:
            raise ValueError(f"Unknown H1 combination: {method}/{arm}")

        self.method = method
        self.arm = arm
        self.backbone = (
            PatchTransformerCompletion(frames) if method == "patch_transformer" else SaitsCompletion(frames)
        )
        self.register_buffer("_lags", torch.arange(KERNEL_TAPS, dtype=torch.float32), persistent=False)
        if arm == "e":
            self.register_parameter("raw_decay", None)
        else:
            self.raw_decay = nn.Parameter(torch.tensor([
                math.sqrt(matched_decay(target, KERNEL_TAPS)) for target in TARGET_LAGS
            ], dtype=torch.float32))
            if any(
                abs(row["mean_lag_frames"] - target) > 1e-5
                for row, target in zip(self.band_diagnostics(), TARGET_LAGS, strict=True)
            ):
                raise ValueError("H1 FP32 initialization did not match the registered mean lags")

            if method == "patch_transformer":
                patch = self.backbone
                patch.embedding = _ExtendedProjection(
                    patch.embedding, patch.max_part_joints * FEATURES_PER_JOINT,
                )
            else:
                saits = self.backbone.backbone
                for embedding in (saits.embedding_1, saits.embedding_2):
                    embedding.embedding_layer = _ExtendedProjection(
                        embedding.embedding_layer, 17 * FEATURES_PER_JOINT,
                    )

    def _kernel_weights(self) -> torch.Tensor:
        rates = self.raw_decay.float().square()
        weights = torch.exp(-rates[:, None] * self._lags.float())
        return weights / weights.sum(dim=1, keepdim=True)

    @torch.no_grad()
    def band_diagnostics(self) -> list[dict[str, float | int]]:
        """Report normalized kernel statistics before the mask renormalization.

        Effective support is the farthest lag whose single-sided coefficient
        exceeds the denominator threshold. Combined support depends on the
        observation mask, so also report the actual weight at the truncation.
        """
        if self.raw_decay is None:
            return []
        weights = self._kernel_weights()
        lags = self._lags.float()
        support = torch.where(weights > SUPPORT_THRESHOLD, lags, 0.0).amax(dim=1)
        columns = torch.stack((self.raw_decay.float().square(), weights @ lags, support, weights[:, -1]), dim=1)
        return [
            {
                "band": band + 1,
                "lambda": rate,
                "mean_lag_frames": mean,
                "effective_support_frames": int(reach),
                "last_tap_weight": edge_weight,
            }
            for band, (rate, mean, reach, edge_weight) in enumerate(columns.cpu().tolist())
        ]

    def _boundary_features(self, motion: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, frames, joints, coords = motion.shape
        with torch.autocast(device_type=motion.device.type, enabled=False):
            interpolated = linear_interpolate(motion.float(), mask)
            signal = interpolated.flatten(2).transpose(1, 2)
            increments = signal.diff(dim=-1, prepend=signal[..., :1])
            visible = mask.bool().expand(-1, -1, -1, coords).flatten(2).transpose(1, 2)
            both = visible[..., 1:] & visible[..., :-1]
            increment_visibility = torch.cat((torch.zeros_like(visible[..., :1]), both), dim=-1)
            centered = [
                masked_bidirectional_context(increments, increment_visibility, weights) - increments
                for weights in self._kernel_weights()
            ]
            return torch.stack(centered, dim=-1).reshape(batch, joints, coords, frames, len(TARGET_LAGS)).permute(
                0, 3, 1, 4, 2
            ).flatten(-2)

    def _patch_inputs(self, features: torch.Tensor) -> Iterator[torch.Tensor]:
        patch = self.backbone
        for part in patch.body_parts:
            values = features[:, :, list(part)]
            # Padded joint slots and the part order match native Patch embedding.
            yield F.pad(values, (0, 0, 0, patch.max_part_joints - len(part))).flatten(2)

    def _patch_prediction(self, visible: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.raw_decay is None:
            _, uncovered = self.backbone(visible, mask, return_uncovered=True)
        else:
            features = self._boundary_features(visible, mask)
            with _embedding_inputs(self._patch_inputs(features)):
                _, uncovered = self.backbone(visible, mask, return_uncovered=True)
        return project(uncovered, visible, mask)[0]

    def _saits_reconstructions(
        self, visible: torch.Tensor, mask: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        if self.raw_decay is None:
            return self.backbone._reconstruct(visible, mask)
        # PyPOTS 1.5 uses the first projection for (X, M) and the second
        # projection for (X_prime, M). Both receive identical boundary input.
        features = self._boundary_features(visible, mask).flatten(2)
        with _embedding_inputs(iter((features, features))):
            return self.backbone._reconstruct(visible, mask)

    def forward(self, motion: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        visible = torch.where(mask.bool(), motion, 0.0)
        if self.method == "patch_transformer":
            return self._patch_prediction(visible, mask)
        reconstructions, _ = self._saits_reconstructions(visible, mask)
        return project(reconstructions[-1].reshape_as(visible), visible, mask)[0]

    def _saits_loss_terms(
        self, target: torch.Tensor, mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        visible = torch.where(mask.bool(), target, 0.0)
        reconstructions, observed = self._saits_reconstructions(visible, mask)
        projected, _ = project(reconstructions[-1].reshape_as(visible), visible, mask)
        flat_target = target.flatten(2)
        ort = sum(_masked_mae(value, flat_target, observed) for value in reconstructions) / 3
        mit = _masked_mae(projected.flatten(2), flat_target, ~observed)
        return ort, mit

    def training_loss(self, target: torch.Tensor, mask: torch.Tensor, config: PilotConfig) -> torch.Tensor:
        if self.method == "patch_transformer":
            return completion_loss(self(target, mask), target, mask, config)[0]
        ort, mit = self._saits_loss_terms(target, mask)
        return SAITS_CONFIG["ort_weight"] * ort + SAITS_CONFIG["mit_weight"] * mit


def build_h1_model(method: str, arm: str, frames: int = 128) -> H1Completion:
    """Build a fresh H1 model; no learned weights are used for initialization."""
    return H1Completion(method, arm, frames)


def _check_projection(device: torch.device) -> None:
    visible = torch.zeros((1, 6, 4, 3), device=device)
    mask = torch.zeros_like(visible[..., :1])
    mask[:, (0, 4), 0] = 1
    mask[:, 3:, 1] = 1
    mask[:, :3, 2] = 1
    uncovered = torch.arange(1.0, 7.0, device=device).view(1, 6, 1, 1).expand_as(visible).clone().requires_grad_()
    result, _ = project(uncovered, visible, mask)
    expected = visible.new_tensor([
        [0, 0, 0, 0, 0, 1], [-3, -2, -1, 0, 0, 0],
        [0, 0, 0, 1, 2, 3], [1, 2, 3, 4, 5, 6],
    ]).t().view(1, 6, 4, 1).expand_as(visible)
    torch.testing.assert_close(result, expected, rtol=0.0, atol=1e-6)
    result.sum().backward()
    assert uncovered.grad[mask.bool().expand_as(visible)].abs().sum().item() > 0


def _check_saits_objective(model: H1Completion, target: torch.Tensor, mask: torch.Tensor) -> None:
    ort, mit = model._saits_loss_terms(target, mask)
    reconstructions, observed = model.backbone._reconstruct(target, mask)
    flat_target = target.flatten(2)
    raw_mit = _masked_mae(reconstructions[-1], flat_target, ~observed)
    baseline = model.backbone.training_loss(target, mask)
    assert torch.equal(ort + raw_mit, baseline)
    expected_mit = _masked_mae(model(target, mask).flatten(2), flat_target, ~observed)
    assert torch.equal(mit, expected_mit)


def smoke_h1_models(device: str | torch.device = "cpu", *, include_saits: bool = True) -> None:
    """Run synthetic acceptance without opening any experiment data."""
    device = torch.device(device)
    _check_projection(device)
    frames = 16
    config = PilotConfig(frames=frames)
    target = torch.randn((2, frames, 17, 3), generator=torch.Generator().manual_seed(20261201)).to(device)
    mask = torch.ones_like(target[..., :1])
    mask[:, 3:11, :5] = 0
    mask[:, :-3, 5] = 0
    mask[:, 3:, 6] = 0
    mask[:, :, 7] = 0
    expected_delta = {"patch_transformer": 5763, "saits": 78339}
    methods = tuple(expected_delta) if include_saits else ("patch_transformer",)
    for method in methods:
        torch.manual_seed(20261201)
        model_e = build_h1_model(method, "e", frames).to(device).eval()
        e_rng = torch.random.get_rng_state()
        torch.manual_seed(20261201)
        model_eb = build_h1_model(method, "eb", frames).to(device).eval()
        assert torch.equal(e_rng, torch.random.get_rng_state())
        matched = model_eb.state_dict()
        for name, value in model_e.state_dict().items():
            assert torch.equal(value, matched[name]), name
        torch.manual_seed(20261201)
        original = (
            PatchTransformerCompletion(frames) if method == "patch_transformer" else SaitsCompletion(frames)
        ).to(device)
        counts = [sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
                  for model in (original, model_e, model_eb)]
        assert counts[0] == counts[1] and counts[2] - counts[1] == expected_delta[method]
        assert model_e.raw_decay is None and model_eb.raw_decay.shape == (3,)

        with torch.no_grad():
            if method == "patch_transformer":
                # Nonzero heads expose changes in embedding even at initialization.
                for head_e, head_eb in zip(model_e.backbone.output_heads, model_eb.backbone.output_heads, strict=True):
                    head_e.weight.fill_(0.025)
                    head_eb.weight.copy_(head_e.weight)
            original_prediction = model_e(target, mask)
            assert torch.equal(original_prediction, model_eb(target, mask))
            altered = torch.where(mask.bool(), target, target + 250)
            assert torch.equal(original_prediction, model_e(altered, mask))
            assert torch.equal(original_prediction, model_eb(altered, mask))
            observed = mask.bool().expand_as(target)
            assert torch.equal(original_prediction[observed], target[observed])
            if method == "saits":
                _check_saits_objective(model_e, target, mask)
            for module in model_eb.modules():
                if isinstance(module, _ExtendedProjection):
                    # Exercise gradient into decay after the extra columns begin learning.
                    module.boundary_weight.copy_(torch.randn_like(module.boundary_weight) * 0.01)

        for model in (model_e, model_eb):
            model.train()
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = model.training_loss(target, mask, config)
            assert torch.isfinite(loss)
            loss.backward()
            grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            assert grads and all(torch.isfinite(grad).all() for grad in grads)
            if model.raw_decay is not None:
                assert model.raw_decay.grad is not None and torch.count_nonzero(model.raw_decay.grad)
        print(f"H1 synthetic acceptance: {method} passed on {device}", flush=True)
