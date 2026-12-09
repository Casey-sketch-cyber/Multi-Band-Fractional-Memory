from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from unittest.mock import patch

import torch

from fractional_models import MemoryTemporalConvNet, TemporalMemoryAdapter


def assert_matches(actual: torch.Tensor, expected: torch.Tensor) -> float:
    if actual.dtype == torch.float64:
        torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)
    else:
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    return float((actual - expected).abs().max())


def synthetic_mask(signal: torch.Tensor) -> torch.Tensor:
    mask = torch.ones_like(signal)
    mask[0, :3, 17:89] = 0  # Bounded gap.
    mask[0, 3:6, :48] = 0  # Missing left endpoint.
    mask[0, 6:9, 66:] = 0  # Missing right endpoint.
    mask[0, 9:12, :] = 0  # No visible support.
    mask[1, :, :] = 0
    mask[1, :, 63:65] = 1  # Sparse support comparable to the stability regression.
    return mask


@torch.no_grad()
def check_outputs(device: torch.device) -> dict[str, float]:
    result = {}
    for mode, bands in (("fractional", 3), ("exponential", 3), ("free", 3), ("tempered", 3), ("tempered", 1)):
        for dtype in (torch.float32, torch.float64):
            options = {"order_ranges": ((0.35, 0.65),)} if bands == 1 else {}
            model = MemoryTemporalConvNet(
                128, mode, joints=17, width=16, dilations=(1, 2),
                output_projection=True, **options,
            ).to(device=device)
            if dtype == torch.float64:
                model.double()
            model.eval()
            adapter = model.memory
            assert not adapter.use_fused_inference
            adapter.use_fused_inference = True
            if mode == "fractional":
                # Exercise distinct orders for each joint, not just repeated K3 orders.
                adapter.raw_orders.uniform_(-0.5, 0.5)
            if mode == "tempered":
                adapter.raw_decay.uniform_(0.05, 0.8)
            adapter.projection.weight.normal_(std=0.05)
            model.output.weight.normal_(std=0.02)
            signal = torch.randn(2, 51, 128, device=device, dtype=dtype)
            visibility = synthetic_mask(signal)
            error = assert_matches(
                adapter._band_features(signal, visibility),
                adapter._reference_band_features(signal, visibility),
            )
            motion = signal.transpose(1, 2).reshape(2, 128, 17, 3)
            mask = visibility[:, ::3, :].transpose(1, 2).unsqueeze(-1)
            with patch.object(adapter, "_band_features", adapter._reference_band_features):
                expected = model(motion, mask)
            actual = model(motion, mask)
            error = max(error, assert_matches(actual, expected))
            observed = mask.bool().expand_as(motion)
            torch.testing.assert_close(actual[observed], motion[observed], rtol=0, atol=0)
            result[f"{mode}_{bands}_{dtype}"] = error
    return result


@torch.no_grad()
def check_cache(device: torch.device) -> None:
    adapter = TemporalMemoryAdapter(12, "tempered").to(device).eval()
    adapter.use_fused_inference = True
    signal = torch.randn(2, 12, 128, device=device)
    visibility = synthetic_mask(signal)
    before = adapter._band_features(signal, visibility)
    weights = adapter._inference_kernels(signal)
    assert adapter._inference_kernels(signal) is weights
    state_names = set(adapter.state_dict())
    assert all("cache" not in name for name in state_names)

    adapter.raw_decay.add_(0.9)
    assert adapter._inference_kernels(signal) is not weights
    updated = adapter._band_features(signal, visibility)
    assert not torch.allclose(updated, before)
    assert_matches(updated, adapter._reference_band_features(signal, visibility))

    replacement = TemporalMemoryAdapter(12, "tempered").to(device)
    adapter.load_state_dict(replacement.state_dict(), assign=True)
    assert_matches(adapter._band_features(signal, visibility), before)
    adapter.load_state_dict(replacement.state_dict())
    assert_matches(adapter._band_features(signal, visibility), before)

    adapter.double()
    assert adapter._inference_kernel_cache is None
    assert_matches(
        adapter._band_features(signal.double(), visibility.double()),
        adapter._reference_band_features(signal.double(), visibility.double()),
    )

    reduced_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    reduced = signal.to(dtype=reduced_dtype)
    adapter.float()
    with torch.autocast(device_type=device.type, dtype=reduced_dtype):
        assert_matches(
            adapter._band_features(reduced, visibility),
            adapter._reference_band_features(reduced, visibility),
        )

    with torch.inference_mode():
        inferred = TemporalMemoryAdapter(12, "tempered").to(device).eval()
        inferred.use_fused_inference = True
        assert_matches(
            inferred._band_features(signal, visibility),
            inferred._reference_band_features(signal, visibility),
        )


def check_gradients(device: torch.device) -> dict[str, float]:
    adapter = TemporalMemoryAdapter(12, "tempered").to(device).eval()
    adapter.use_fused_inference = True
    with torch.no_grad():
        adapter.projection.weight.normal_(std=0.05)
    reference = deepcopy(adapter)
    signal = torch.randn(2, 12, 128, device=device).requires_grad_()
    reference_signal = signal.detach().clone().requires_grad_()
    visibility = synthetic_mask(signal)

    # The bridge gathers each gap endpoint at multiple positions. Use deterministic
    # CUDA backward reductions so repeated runs of the legacy path compare exactly.
    deterministic_mode = torch.get_deterministic_debug_mode()
    try:
        if device.type == "cuda":
            torch.use_deterministic_algorithms(True)
        with (
            patch(
                "fractional_models._grouped_bidirectional_bands",
                side_effect=AssertionError("Autograd must use the reference kernel path"),
            ),
            patch.object(adapter, "_reference_band_features", wraps=adapter._reference_band_features) as legacy,
        ):
            actual = adapter(signal, visibility)
            legacy.assert_called_once()
            assert adapter._inference_kernel_cache is None
            actual.square().mean().backward()
        with patch.object(reference, "_band_features", reference._reference_band_features):
            expected = reference(reference_signal, visibility)
            expected.square().mean().backward()
    finally:
        torch.set_deterministic_debug_mode(deterministic_mode)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    gradients = [("signal", signal.grad, reference_signal.grad)]
    for (name, candidate), (reference_name, parameter) in zip(
        adapter.named_parameters(), reference.named_parameters(), strict=True,
    ):
        assert name == reference_name
        gradients.append((name, candidate.grad, parameter.grad))
    errors = {}
    for name, candidate, target in gradients:
        assert candidate is not None and target is not None
        assert torch.isfinite(candidate).all() and torch.isfinite(target).all()
        torch.testing.assert_close(candidate, target, rtol=0, atol=0, msg=lambda msg: f"{name} gradient: {msg}")
        errors[name] = float((candidate - target).abs().max())
    assert adapter.raw_beta.grad.abs().max() > 0
    assert adapter.raw_decay.grad.abs().max() > 0
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(20261201)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    errors = check_outputs(device)
    check_cache(device)
    gradient_errors = check_gradients(device)
    print(json.dumps({
        "device": args.device,
        "maximum_absolute_errors": errors,
        "gradient_comparison": "exact",
        "cuda_gradient_deterministic_algorithms": device.type == "cuda",
        "maximum_gradient_absolute_errors": gradient_errors,
    }, indent=2))


if __name__ == "__main__":
    main()
