"""Estimate D2 forward arithmetic from model and input shapes."""

from torch import nn


GFLOP_ESTIMATION = (
    "Nominal arithmetic per 128-frame, 17-joint, XYZ window. One multiply-add "
    "counts as two FLOPs. Includes dense projections, GRU gate matrices, "
    "attention score and value products, convolutions, linear interpolation "
    "arithmetic, and Hankel covariance and low-rank projections. Excludes "
    "the driver-dependent Hankel eigendecomposition, index operations, "
    "elementwise routing, normalization, activations, bias additions, memory "
    "traffic, padding, and kernel-coefficient construction. Reference and "
    "fused ECB-TGL use the same nominal convolution arithmetic."
)


def _encoder_macs(encoder: nn.TransformerEncoder, tokens: int) -> int:
    macs = 0
    for layer in encoder.layers:
        attention = layer.self_attn
        weights = (
            attention.in_proj_weight.numel() + attention.out_proj.weight.numel()
            + layer.linear1.weight.numel() + layer.linear2.weight.numel()
        )
        macs += tokens * weights + 2 * tokens**2 * attention.embed_dim
    return macs


def _saits_macs(backbone: nn.Module, frames: int) -> int:
    # Both DMSA blocks apply all linear layers at each time step.
    projection_weights = sum(
        layer.weight.numel() for layer in backbone.modules() if isinstance(layer, nn.Linear)
    )
    layers = (*backbone.layer_stack_for_first_block, *backbone.layer_stack_for_second_block)
    attention_width = sum(
        layer.slf_attn.n_heads * (layer.slf_attn.d_k + layer.slf_attn.d_v) for layer in layers
    )
    return frames * projection_weights + frames**2 * attention_width


def _router_macs(router: nn.Module, memory: nn.Module | None, frames: int) -> int:
    # All D2 router Conv1d layers preserve frame count. The weight tensor
    # already accounts for groups, including the bridge's projection.
    macs = frames * sum(
        layer.weight.numel() for layer in router.modules() if isinstance(layer, nn.Conv1d)
    )
    if memory is not None:
        bands = memory.mix_logits.shape[1] if memory.mix_logits is not None else 1
        taps = sum(memory.finite_windows) if memory.mode == "integer" else bands * memory.kernel_size
        # Left/right passes for both signal and visibility, then band mixing.
        macs += 4 * frames * memory.channels * taps
        if memory.mix_logits is not None:
            macs += frames * memory.channels * bands
    return macs


def estimate_gflops(model, method: str, memory: nn.Module | None, config) -> float | None:
    """Return nominal GFLOP/window without running a forward or touching CUDA."""
    frames = config.frames
    coordinates = 17 * 3
    # Per coordinate: weight division, endpoint difference, multiply, add.
    interpolate = 4 * frames * coordinates
    if method == "pchip":
        return None
    if method == "linear":
        return interpolate / 1e9
    if method == "hankel":
        window = config.hankel_window
        rank = min(config.hankel_rank, window)
        rows = frames - window + 1
        macs = coordinates * rows * (window**2 + 2 * window * rank)
    elif method == "bigru":
        recurrent_weights = sum(
            weight.numel()
            for name, weight in model.recurrent.named_parameters()
            if name.startswith("weight_")
        )
        macs = frames * (model.embedding.weight.numel() + recurrent_weights + model.output.weight.numel())
    elif method == "transformer":
        macs = frames * (model.embedding.weight.numel() + model.output.weight.numel())
        macs += _encoder_macs(model.temporal, frames)
    elif method == "patch_transformer":
        parts = len(model.output_heads)
        macs = frames * (
            parts * model.embedding.weight.numel() + sum(head.weight.numel() for head in model.output_heads)
        )
        macs += frames * _encoder_macs(model.spatial_encoder, parts)
        macs += parts * _encoder_macs(model.temporal_encoder, frames)
    elif method == "saits":
        macs = _saits_macs(model.backbone, frames)
        interpolate = 0
    elif method in {"B0", "B3_K1", "B3_K5"}:
        macs = _router_macs(model, memory, frames)
        # Router, short expert, long-expert wrapper, and long-expert backbone.
        interpolate *= 4
    else:
        raise ValueError(f"No D2 arithmetic estimate for {method}")
    return (2 * macs + interpolate) / 1e9
