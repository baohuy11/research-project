"""Memory-safe last-token (t = -1) residual decomposition hooks.

The main forward pass keeps SDPA. Inside a forward hook on each decoder layer's
`self_attn`, we recompute q (for the last position only), k and v (all N positions)
from the attention module's own input, apply the model's own RoPE function, and
compute softmax attention weights for the single query t = -1. Cost is O(N) per
layer; no N x N attention map is ever materialised.

Δh_Attn at t = -1 then splits exactly into per-segment parts because the output is
linear in the value vectors:

    Δh_seg = W_o · concat_k( Σ_{j ∈ seg} α_{t,j}^k v_j^k )      seg ∈ {vis, txt, sys}

A forward hook on `mlp` supplies Δh_MLP for the same layer, after which the layer's
VRR scalars are computed in float32 and moved to the CPU right away.

Assumptions (checked by assertions where possible):
  * decoder layer exposes `.self_attn` and `.mlp`; pre-norm residual update
        h = h + self_attn(input_layernorm(h));  h = h + mlp(post_attention_layernorm(h))
  * `self_attn` has q_proj / k_proj / v_proj / o_proj (o_proj without bias),
    `head_dim`, `scaling`, and receives `hidden_states` and
    `position_embeddings=(cos, sin)` with cos/sin of shape [B, N, head_dim]
  * the attention module's Python module defines `apply_rotary_pos_emb(q, k, cos, sin)`
  * batch size 1, no padding, no KV cache (a single prefill forward, `use_cache=False`)
"""

from __future__ import annotations

import inspect
import sys
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from .masks import TokenMasks
from .metrics import EPS, compute_layer_metrics

SEGMENTS = ("vis", "txt", "sys")


def _get_rope_fn(attn: nn.Module):
    mod = sys.modules[type(attn).__module__]
    fn = getattr(mod, "apply_rotary_pos_emb", None)
    if fn is None or not callable(fn):
        raise AttributeError(
            f"{type(attn).__module__} has no `apply_rotary_pos_emb`; the RoPE path for "
            f"{type(attn).__name__} must be wired manually."
        )
    return fn


class LastTokenVRRRecorder:
    """Registers removable hooks on every decoder layer and records per-layer VRR scalars.

    Usage:
        with LastTokenVRRRecorder(layers) as rec:
            for sample in data:
                rec.set_masks(masks)
                model(**inputs, use_cache=False)
                per_layer = rec.collect()       # {metric: [L floats]}
    """

    def __init__(
        self,
        layers: nn.ModuleList,
        recon_rtol: float = 0.05,
        eps: float = EPS,
        keep_vectors: bool = False,
    ) -> None:
        self.layers = layers
        self.num_layers = len(layers)
        self.recon_rtol = recon_rtol
        self.eps = eps
        self.keep_vectors = keep_vectors

        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._masks: TokenMasks | None = None
        self._pending: dict[int, dict[str, torch.Tensor]] = {}
        self._records: dict[int, dict[str, float]] = {}
        self._vectors: dict[int, dict[str, torch.Tensor]] = {}
        self._sig_cache: dict[type, inspect.Signature] = {}

        for i, layer in enumerate(layers):
            for name in ("self_attn", "mlp"):
                if not hasattr(layer, name):
                    raise AttributeError(f"decoder layer {i} ({type(layer).__name__}) has no `.{name}`")
            attn = layer.self_attn
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "head_dim", "scaling"):
                if not hasattr(attn, name):
                    raise AttributeError(f"layer {i} self_attn ({type(attn).__name__}) has no `.{name}`")
            if attn.o_proj.bias is not None:
                raise NotImplementedError(
                    f"layer {i}: o_proj has a bias; the exact vis/txt/sys split would need a bias term."
                )
            _get_rope_fn(attn)  # fail at construction time, not mid-run

    # ------------------------------------------------------------------ lifecycle
    def attach(self) -> "LastTokenVRRRecorder":
        if self._handles:
            raise RuntimeError("hooks already attached")
        for idx, layer in enumerate(self.layers):
            self._handles.append(
                layer.self_attn.register_forward_hook(partial(self._attn_hook, idx), with_kwargs=True)
            )
            self._handles.append(layer.mlp.register_forward_hook(partial(self._mlp_hook, idx)))
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._reset()

    def __enter__(self) -> "LastTokenVRRRecorder":
        return self.attach()

    def __exit__(self, *exc) -> None:
        self.remove()

    def _reset(self) -> None:
        self._masks = None
        self._pending.clear()
        self._records.clear()
        self._vectors.clear()

    # ------------------------------------------------------------------ per sample
    def set_masks(self, masks: TokenMasks) -> None:
        masks.validate()
        if self._records or self._pending:
            raise RuntimeError("previous sample was not collected; call collect() after each forward")
        self._vectors.clear()
        self._masks = masks

    def collect(self) -> dict[str, list[float]]:
        """Return {metric_name: [value for layer 0..L-1]} for the last forward and reset."""
        if self._pending:
            raise RuntimeError(f"attention hooks fired without matching MLP hooks for layers {sorted(self._pending)}")
        missing = [i for i in range(self.num_layers) if i not in self._records]
        if missing:
            raise RuntimeError(f"no VRR record for layers {missing}; did the forward pass run with hooks attached?")
        keys = self._records[0].keys()
        out = {k: [self._records[i][k] for i in range(self.num_layers)] for k in keys}
        self._records.clear()
        self._masks = None
        return out

    def collect_vectors(self) -> dict[int, dict[str, torch.Tensor]]:
        """Raw per-layer vectors (CPU, float32), only when keep_vectors=True. Call before collect()."""
        if not self.keep_vectors:
            raise RuntimeError("recorder was built with keep_vectors=False")
        out = dict(self._vectors)
        self._vectors.clear()
        return out

    # ------------------------------------------------------------------ hooks
    def _bind(self, module: nn.Module, args: tuple, kwargs: dict) -> dict:
        cls = type(module)
        if cls not in self._sig_cache:
            self._sig_cache[cls] = inspect.signature(module.forward)
        return self._sig_cache[cls].bind_partial(*args, **kwargs).arguments

    @torch.no_grad()
    def _attn_hook(self, idx: int, module: nn.Module, args: tuple, kwargs: dict, output) -> None:
        if self._masks is None:
            raise RuntimeError("VRR hooks fired but no masks were set; call set_masks() before the forward pass")

        bound = self._bind(module, args, kwargs)
        extra = bound.get("kwargs", {})  # catches names if a decorator hides the real signature
        x = bound.get("hidden_states", extra.get("hidden_states"))  # [B, N, D], post input_layernorm
        pos = bound.get("position_embeddings", extra.get("position_embeddings"))  # (cos, sin)
        if x is None or pos is None:
            raise RuntimeError(f"layer {idx}: could not find `hidden_states` / `position_embeddings` in self_attn call")
        cache = bound.get("cache", extra.get("cache", extra.get("past_key_values")))
        if cache is not None:
            raise RuntimeError(f"layer {idx}: a KV cache was passed; run the forward with use_cache=False")

        B, N, _ = x.shape
        assert B == 1, f"VRR hooks assume batch size 1 (no padding), got B={B}"
        self._masks.validate(N)
        sw = getattr(module, "sliding_window", None)
        assert sw is None or sw >= N, f"layer {idx}: sliding window {sw} < N={N}; last-token keys would be truncated"

        hd = module.head_dim
        cos, sin = pos
        assert cos.shape[-2:] == (N, hd) and sin.shape == cos.shape, (
            f"layer {idx}: unexpected RoPE shapes cos={tuple(cos.shape)} sin={tuple(sin.shape)}, want [B, {N}, {hd}]"
        )
        rope = _get_rope_fn(module)

        # Projections, in the model dtype (bf16), exactly as the module computes them.
        q_last = module.q_proj(x[:, -1:, :]).view(B, 1, -1, hd).transpose(1, 2)  # [B, H_q, 1, d_h]
        k = module.k_proj(x).view(B, N, -1, hd).transpose(1, 2)  # [B, H_kv, N, d_h]
        v = module.v_proj(x).view(B, N, -1, hd).transpose(1, 2)  # [B, H_kv, N, d_h]

        # RoPE (post-RoPE q and k, as used by the real attention).
        q_last, _ = rope(q_last, q_last, cos[:, -1:], sin[:, -1:])  # [B, H_q, 1, d_h]
        _, k = rope(k, k, cos, sin)  # [B, H_kv, N, d_h]

        H_q, H_kv = q_last.shape[1], k.shape[1]
        assert H_q % H_kv == 0, f"layer {idx}: H_q={H_q} not divisible by H_kv={H_kv}"
        n_rep = H_q // H_kv
        # GQA: query head h uses kv head h // n_rep (same ordering as HF `repeat_kv`).
        k = k.repeat_interleave(n_rep, dim=1)  # [B, H_q, N, d_h]
        v = v.repeat_interleave(n_rep, dim=1)  # [B, H_q, N, d_h]

        # Last-token attention weights, float32. Causal mask is all-ones for the final query.
        scores = torch.matmul(q_last.float(), k.float().transpose(-2, -1)) * module.scaling  # [B, H_q, 1, N]
        alpha = torch.softmax(scores, dim=-1)  # [B, H_q, 1, N]

        seg = torch.stack([self._masks.vis, self._masks.txt, self._masks.sys]).to(
            device=x.device, dtype=torch.float32
        )  # [3, N]
        w = alpha * seg[None, None, :, :]  # [B, H_q, 3, N]  (segment-masked attention weights)
        z = torch.matmul(w, v.float())  # [B, H_q, 3, d_h]
        z = z.transpose(1, 2).reshape(B, 3, H_q * hd)  # [B, 3, H_q*d_h]  (head-major, as in attn_output.reshape)
        parts = F.linear(z, module.o_proj.weight.float())  # [B, 3, D]

        d_recon = parts.sum(dim=1)  # [B, D]
        attn_out = output[0] if isinstance(output, tuple) else output  # [B, N, D]
        d_actual = attn_out[:, -1, :].float()  # [B, D]
        rel_err = (
            torch.linalg.vector_norm(d_recon - d_actual, dim=-1)
            / (torch.linalg.vector_norm(d_actual, dim=-1) + self.eps)
        )  # [B]
        if float(rel_err.max()) > self.recon_rtol:
            raise RuntimeError(
                f"layer {idx}: last-token attention reconstruction error {float(rel_err.max()):.4f} "
                f"> recon_rtol={self.recon_rtol}. The recomputed q/k/v/RoPE path does not match the model."
            )

        attn_mass = w.sum(-1).mean(1)  # [B, 3]  raw attention mass per segment, averaged over heads

        self._pending[idx] = {
            "d_vis": parts[:, 0],
            "d_txt": parts[:, 1],
            "d_sys": parts[:, 2],
            "d_attn_recon": d_recon,
            "d_attn_actual": d_actual,
            "attn_mass": attn_mass,
            "recon_rel_err": rel_err,
        }

    @torch.no_grad()
    def _mlp_hook(self, idx: int, module: nn.Module, args: tuple, output) -> None:
        if self._masks is None:
            raise RuntimeError("VRR MLP hook fired but no masks were set")
        p = self._pending.pop(idx, None)
        if p is None:
            raise RuntimeError(f"layer {idx}: MLP hook fired before the attention hook")
        mlp_out = output[0] if isinstance(output, tuple) else output  # [B, N, D]
        d_mlp = mlp_out[:, -1, :].float()  # [B, D]

        m = compute_layer_metrics(
            p["d_vis"], p["d_txt"], p["d_sys"], p["d_attn_recon"], p["d_attn_actual"], d_mlp, eps=self.eps
        )
        rec = {k: float(v.item()) for k, v in m.items()}  # B == 1; .item() syncs and moves to CPU
        for j, s in enumerate(SEGMENTS):
            rec[f"attn_mass_{s}"] = float(p["attn_mass"][0, j].item())
        rec["recon_rel_err"] = float(p["recon_rel_err"].item())
        self._records[idx] = rec

        if self.keep_vectors:
            self._vectors[idx] = {
                k: p[k].detach().cpu() for k in ("d_vis", "d_txt", "d_sys", "d_attn_actual")
            } | {"d_mlp": d_mlp.detach().cpu()}
