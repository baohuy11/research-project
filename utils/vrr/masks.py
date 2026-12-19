"""Token-segment masks over the full input sequence (length N)."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TokenMasks:
    """Boolean masks of shape [N] over the prompt tokens.

    vis : visual patch tokens only (<|image_pad|> / <IMG_CONTEXT>).
    txt : the user's question text tokens only.
    sys : everything else (BOS, system prompt, role tags, vision start/end markers,
          <|im_end|>, assistant header, optional answer prefix).
    """

    vis: torch.Tensor
    txt: torch.Tensor
    sys: torch.Tensor

    def validate(self, seq_len: int | None = None) -> None:
        for name in ("vis", "txt", "sys"):
            m = getattr(self, name)
            assert m.dtype == torch.bool, f"{name}_mask must be bool, got {m.dtype}"
            assert m.dim() == 1, f"{name}_mask must be 1-D [N], got shape {tuple(m.shape)}"
        n = self.vis.shape[0]
        assert self.txt.shape[0] == n and self.sys.shape[0] == n, (
            f"mask lengths differ: vis={n}, txt={self.txt.shape[0]}, sys={self.sys.shape[0]}"
        )
        if seq_len is not None:
            assert n == seq_len, f"masks have length {n} but the sequence has N={seq_len} tokens"
        # Mutually exclusive and jointly exhaustive.
        total = self.vis.long() + self.txt.long() + self.sys.long()
        assert bool((total == 1).all()), "vis/txt/sys masks must be mutually exclusive and cover every token"
        assert bool(self.vis.any()), "vis_mask is empty (no image tokens found)"
        assert bool(self.txt.any()), "txt_mask is empty (question tokens not found)"
        assert bool(self.sys.any()), "sys_mask is empty"
        # The decision token t = -1 belongs to the template/prefix, never to the image.
        assert not bool(self.vis[-1]), "decision token t=-1 is an image token; prompt construction is wrong"

    def counts(self) -> dict[str, int]:
        return {
            "n_tokens": int(self.vis.shape[0]),
            "n_vis": int(self.vis.sum()),
            "n_txt": int(self.txt.sum()),
            "n_sys": int(self.sys.sum()),
        }
