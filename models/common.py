"""Shared helpers for the VLM loaders: decoder-layer lookup, prompt building, token masks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from PIL import Image
from torch import nn

from utils.vrr.masks import TokenMasks

# Candidate attribute paths (relative to the *ForConditionalGeneration model) for the
# language-model decoder layers, newest layout first.
DECODER_LAYER_PATHS = (
    "model.language_model.layers",  # transformers >= 4.52 / v5: <X>ForConditionalGeneration.model.language_model
    "language_model.layers",  # when the base <X>Model is passed instead of the ForConditionalGeneration
    "model.model.language_model.layers",
    "model.language_model.model.layers",  # language_model wrapped as a *ForCausalLM
    "language_model.model.layers",  # older InternVL / LLaVA-style layout
    "model.layers",  # older Qwen2.5-VL layout (text model directly at .model)
)


def _resolve_path(root: Any, dotted: str) -> Any | None:
    obj = root
    for name in dotted.split("."):
        if not hasattr(obj, name):
            return None
        obj = getattr(obj, name)
    return obj


def get_text_config(model: nn.Module):
    cfg = model.config
    if hasattr(cfg, "get_text_config"):
        return cfg.get_text_config()
    return getattr(cfg, "text_config", cfg)


def get_decoder_layers(model: nn.Module) -> tuple[nn.ModuleList, str]:
    """
    Return (decoder layers, attribute path) of the language model.

    Tries DECODER_LAYER_PATHS in order and accepts the first nn.ModuleList whose
    length equals text_config.num_hidden_layers and whose layers expose .self_attn and .mlp.
    """
    n_expected = get_text_config(model).num_hidden_layers
    tried = []
    for path in DECODER_LAYER_PATHS:
        layers = _resolve_path(model, path)
        if layers is None:
            tried.append(f"{path}: missing")
            continue
        if not isinstance(layers, nn.ModuleList):
            tried.append(f"{path}: {type(layers).__name__}, not ModuleList")
            continue
        if len(layers) != n_expected:
            tried.append(f"{path}: len {len(layers)} != num_hidden_layers {n_expected}")
            continue
        if not all(hasattr(layer, "self_attn") and hasattr(layer, "mlp") for layer in layers):
            tried.append(f"{path}: layers lack .self_attn/.mlp")
            continue
        return layers, path
    raise AttributeError(
        f"could not locate decoder layers on {type(model).__name__}. Tried:\n  " + "\n  ".join(tried)
    )


@dataclass
class VLMBundle:
    """A loaded model + processor and the model-specific bits the VRR pipeline needs."""

    model_id: str
    family: str  # "qwen2_5_vl" | "internvl"
    model: nn.Module
    processor: Any
    image_token_id: int  # id of the visual patch token (<|image_pad|> / <IMG_CONTEXT>)
    processor_call_kwargs: dict[str, Any] = field(default_factory=dict)  # e.g. image size settings

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    @property
    def decoder_layers(self) -> nn.ModuleList:
        return get_decoder_layers(self.model)[0]

    @property
    def input_device(self) -> torch.device:
        return self.model.get_input_embeddings().weight.device


def build_prompt(bundle: VLMBundle, question: str, assistant_prefix: str = "") -> str:
    """One user turn = [image, question], then the assistant header (+ optional answer prefix)."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question},
            ],
        }
    ]
    prompt = bundle.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert isinstance(prompt, str), f"apply_chat_template(tokenize=False) returned {type(prompt)}"
    return prompt + assistant_prefix


def build_token_masks(
    input_ids: torch.Tensor,
    tokenizer,
    image_token_id: int,
    question: str,
) -> TokenMasks:
    """
    vis / txt / sys masks over the *expanded* input_ids (image tokens already inserted).

    vis: input_ids == image_token_id
    txt: tokens whose character span lies entirely inside the question text (which must
         appear after the last image token, i.e. inside the user turn)
    sys: everything else

    The character spans come from re-encoding the decoded sequence with a fast tokenizer;
    we assert the re-encoding reproduces input_ids exactly, so the offsets are trustworthy.
    """
    assert input_ids.dim() == 1, f"expected 1-D input_ids, got shape {tuple(input_ids.shape)}"
    ids = input_ids.tolist()
    n = len(ids)

    vis = input_ids == image_token_id  # [N]
    if not bool(vis.any()):
        raise ValueError(f"no image tokens (id={image_token_id}) in input_ids")

    if not getattr(tokenizer, "is_fast", False):
        raise TypeError("build_token_masks needs a fast tokenizer (offset mapping)")
    decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    enc = tokenizer(decoded, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc["input_ids"]) != ids:
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(enc["input_ids"], ids)) if a != b), min(len(enc["input_ids"]), n)
        )
        raise RuntimeError(
            f"re-tokenisation of the decoded prompt does not reproduce input_ids "
            f"(len {len(enc['input_ids'])} vs {n}, first difference at {first_diff}); cannot build txt_mask"
        )
    offsets = enc["offset_mapping"]

    last_vis = int(torch.nonzero(vis).max())
    search_from = offsets[last_vis][1]
    q_start = decoded.find(question, search_from)
    if q_start < 0:
        raise ValueError(f"question text not found after the image tokens in the prompt:\n{question!r}")
    if decoded.find(question, q_start + 1) >= 0:
        raise ValueError("question text occurs more than once after the image tokens; txt span is ambiguous")
    q_end = q_start + len(question)

    special_ids = set(tokenizer.all_special_ids) | {image_token_id}
    txt_list = []
    for i, (s, e) in enumerate(offsets):
        overlaps = s < q_end and e > q_start
        inside = s >= q_start and e <= q_end and e > s
        if overlaps and not inside:
            raise RuntimeError(
                f"token {i} ({tokenizer.convert_ids_to_tokens(ids[i])!r}, chars {s}:{e}) straddles the "
                f"question boundary [{q_start}:{q_end}]"
            )
        if inside and ids[i] in special_ids:
            raise RuntimeError(f"special token {ids[i]} found inside the question span")
        txt_list.append(inside)
    txt = torch.tensor(txt_list, dtype=torch.bool)

    sys = ~(vis | txt)
    masks = TokenMasks(vis=vis.cpu(), txt=txt, sys=sys.cpu())
    masks.validate(n)
    return masks


def build_inputs(
    bundle: VLMBundle,
    image: Image.Image,
    question: str,
    assistant_prefix: str = "",
) -> tuple[dict[str, torch.Tensor], TokenMasks, str]:
    """Processor inputs (batch size 1, on the model's input device), token masks, and prompt text."""
    question = question.strip()
    prompt = build_prompt(bundle, question, assistant_prefix)
    inputs = bundle.processor(
        text=[prompt],
        images=[image],
        return_tensors="pt",
        **bundle.processor_call_kwargs,
    )
    input_ids = inputs["input_ids"]
    assert input_ids.shape[0] == 1, f"expected batch size 1, got {tuple(input_ids.shape)}"
    if "attention_mask" in inputs:
        assert bool(inputs["attention_mask"].all()), "unexpected padding in a batch-size-1 input"

    masks = build_token_masks(input_ids[0], bundle.tokenizer, bundle.image_token_id, question)

    device = bundle.input_device
    inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(bundle.model.dtype)
    return inputs, masks, prompt
