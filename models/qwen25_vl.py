"""Qwen2.5-VL loader (native transformers checkpoints, e.g. Qwen/Qwen2.5-VL-3B-Instruct, -7B-Instruct)."""

from __future__ import annotations

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from .common import VLMBundle, get_decoder_layers

FAMILY = "qwen2_5_vl"
IMAGE_TOKEN = "<|image_pad|>"


def load_qwen25_vl(
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    device_map: str | dict = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> VLMBundle:
    """
    Load Qwen2.5-VL with SDPA attention in eval mode.

    min_pixels / max_pixels bound the resized image area (each visual token covers 28x28
    pixels after the 2x2 merge), so they bound the number of <|image_pad|> tokens.
    They are passed at processor-call time as size={"shortest_edge", "longest_edge"}.
    """
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=dtype,
        attn_implementation="sdpa",
        device_map=device_map,
    )
    model.eval()

    if model.config.model_type != FAMILY:
        raise ValueError(f"{model_id} has model_type={model.config.model_type!r}, expected {FAMILY!r}")

    image_token_id = model.config.image_token_id
    proc_id = getattr(processor, "image_token_id", None)
    if proc_id is not None and proc_id != image_token_id:
        raise ValueError(f"processor image_token_id {proc_id} != model config image_token_id {image_token_id}")
    tok_id = processor.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
    if tok_id != image_token_id:
        raise ValueError(f"{IMAGE_TOKEN} maps to id {tok_id}, but config.image_token_id is {image_token_id}")

    call_kwargs = {}
    if min_pixels is not None or max_pixels is not None:
        size = dict(processor.image_processor.size)
        if min_pixels is not None:
            size["shortest_edge"] = min_pixels
        if max_pixels is not None:
            size["longest_edge"] = max_pixels
        call_kwargs["size"] = size

    get_decoder_layers(model)  # fail now if the layout is unknown
    return VLMBundle(
        model_id=model_id,
        family=FAMILY,
        model=model,
        processor=processor,
        image_token_id=image_token_id,
        processor_call_kwargs=call_kwargs,
    )
