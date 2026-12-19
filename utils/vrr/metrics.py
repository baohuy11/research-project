"""Pure metric math for the Visual Residual Ratio (VRR) family.

All functions take float32 tensors of shape [B, D] (one vector per sample, the
decision token t = -1) and return float32 tensors of shape [B].

Notation (plan.md §2):
    d_vis, d_txt, d_sys : per-segment attention contributions  Δh_vis / Δh_txt / Δh_sys
    d_attn              : Δh_Attn  (= d_vis + d_txt + d_sys [+ o_proj bias])
    d_mlp               : Δh_MLP
    d_block             : Δh_Attn + Δh_MLP
"""

from __future__ import annotations

import math

import torch

EPS = 1e-8


def _check_f32(*tensors: torch.Tensor) -> None:
    for t in tensors:
        assert t.dtype == torch.float32, f"VRR math must run in float32, got {t.dtype}"
        assert t.dim() == 2, f"expected [B, D], got shape {tuple(t.shape)}"
    shapes = {tuple(t.shape) for t in tensors}
    assert len(shapes) == 1, f"shape mismatch between metric inputs: {shapes}"


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(dim=-1)  # [B]


def _norm(a: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(a, ord=2, dim=-1)  # [B]


def vrr_mag(d_vis: torch.Tensor, d_txt: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """VRR-Mag = ||Δvis|| / (||Δvis|| + ||Δtxt|| + eps). In [0, 1]."""
    _check_f32(d_vis, d_txt)
    n_vis = _norm(d_vis)
    return n_vis / (n_vis + _norm(d_txt) + eps)


def vrr_proj(d_part: torch.Tensor, d_attn: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """VRR-Proj(part) = <Δpart, Δattn> / (||Δattn||^2 + eps).

    If d_attn == d_vis + d_txt + d_sys exactly, the three projections sum to 1.
    """
    _check_f32(d_part, d_attn)
    return _dot(d_part, d_attn) / (_dot(d_attn, d_attn) + eps)


def vrr_surv(d_vis: torch.Tensor, d_block: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """VRR-Surv = cos(Δvis, Δattn + Δmlp). In [-1, 1]."""
    _check_f32(d_vis, d_block)
    return _dot(d_vis, d_block) / (_norm(d_vis) * _norm(d_block) + eps)


def cosine(a: torch.Tensor, b: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    _check_f32(a, b)
    return _dot(a, b) / (_norm(a) * _norm(b) + eps)


def compute_layer_metrics(
    d_vis: torch.Tensor,
    d_txt: torch.Tensor,
    d_sys: torch.Tensor,
    d_attn_recon: torch.Tensor,
    d_attn_actual: torch.Tensor,
    d_mlp: torch.Tensor,
    eps: float = EPS,
) -> dict[str, torch.Tensor]:
    """All per-layer scalars for one decoder layer. Every value is a float32 [B] tensor.

    VRR-Proj uses the *reconstructed* Δattn (sum of the segment parts) as the reference
    direction, so proj_vis + proj_txt + proj_sys == 1 holds exactly (up to fp32 rounding).
    VRR-Surv uses the *actual* Δattn produced by the SDPA forward plus the actual Δmlp,
    i.e. exactly what is added to the residual stream.
    """
    _check_f32(d_vis, d_txt, d_sys, d_attn_recon, d_attn_actual, d_mlp)
    d_block = d_attn_actual + d_mlp
    return {
        "mag": vrr_mag(d_vis, d_txt, eps),
        "proj_vis": vrr_proj(d_vis, d_attn_recon, eps),
        "proj_txt": vrr_proj(d_txt, d_attn_recon, eps),
        "proj_sys": vrr_proj(d_sys, d_attn_recon, eps),
        "surv": vrr_surv(d_vis, d_block, eps),
        # Diagnostics (cheap; useful for the "looked, then forgot" analysis in Week 2).
        "cos_vis_mlp": cosine(d_vis, d_mlp, eps),
        "norm_vis": _norm(d_vis),
        "norm_txt": _norm(d_txt),
        "norm_sys": _norm(d_sys),
        "norm_attn": _norm(d_attn_actual),
        "norm_mlp": _norm(d_mlp),
    }


def post_vip_layer_range(num_layers: int, start_frac: float = 0.6) -> range:
    """Layers l in [floor(start_frac * L), L - 1] (0-indexed)."""
    assert 0.0 <= start_frac < 1.0, f"start_frac must be in [0, 1), got {start_frac}"
    start = math.floor(start_frac * num_layers)
    assert start < num_layers
    return range(start, num_layers)


def aggregate_layers(per_layer: list[float], layers: range | list[int]) -> float:
    """Mean of a per-layer scalar over the given layer indices."""
    idx = list(layers)
    assert len(idx) > 0, "empty layer range"
    assert max(idx) < len(per_layer), f"layer index {max(idx)} out of range for {len(per_layer)} layers"
    return float(sum(per_layer[i] for i in idx) / len(idx))
