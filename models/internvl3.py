"""InternVL3 loader (native transformers "-hf" checkpoints, e.g. OpenGVLab/InternVL3-8B-hf)."""

from __future__ import annotations

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from .common import VLMBundle, get_decoder_layers

FAMILY = "internvl"
IMAGE_TOKEN = "<IMG_CONTEXT>"


def load_internvl3(
    model_id: str = "OpenGVLab/InternVL3-8B-hf",
    device_map: str | dict = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    crop_to_patches: bool | None = None,
    max_patches: int | None = None,
) -> VLMBundle:
    """Load InternVL3 (-hf) with SDPA attention in eval mode.

    The -hf preprocessor defaults to crop_to_patches=False (one 448x448 tile, 256
    <IMG_CONTEXT> tokens). Setting crop_to_patches=True enables dynamic tiling
    (up to max_patches tiles + 1 thumbnail, 256 tokens each).
    """
    if not model_id.endswith("-hf"):
        raise ValueError(f"{model_id!r}: use a native transformers '-hf' checkpoint (e.g. OpenGVLab/InternVL3-8B-hf)")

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
    if processor.image_token_id != image_token_id:
        raise ValueError(
            f"processor image_token_id {processor.image_token_id} != model config image_token_id {image_token_id}"
        )
    if processor.image_token != IMAGE_TOKEN:
        raise ValueError(f"processor image token is {processor.image_token!r}, expected {IMAGE_TOKEN!r}")

    call_kwargs = {}
    if crop_to_patches is not None:
        call_kwargs["crop_to_patches"] = crop_to_patches
    if max_patches is not None:
        call_kwargs["max_patches"] = max_patches

    get_decoder_layers(model)  # fail now if the layout is unknown
    return VLMBundle(
        model_id=model_id,
        family=FAMILY,
        model=model,
        processor=processor,
        image_token_id=image_token_id,
        processor_call_kwargs=call_kwargs,
    )
