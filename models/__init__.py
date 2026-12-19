from .common import VLMBundle, build_inputs, build_prompt, build_token_masks, get_decoder_layers


def load_model(model_id: str, device_map="cuda:0", **kwargs) -> VLMBundle:
    """Dispatch on the model id. kwargs go to the family loader (e.g. max_pixels, max_patches)."""
    lid = model_id.lower()
    if "qwen2.5-vl" in lid or "qwen2_5_vl" in lid:
        from .qwen25_vl import load_qwen25_vl

        allowed = {"min_pixels", "max_pixels", "dtype"}
        return load_qwen25_vl(model_id, device_map=device_map, **{k: v for k, v in kwargs.items() if k in allowed})
    if "internvl" in lid:
        from .internvl3 import load_internvl3

        allowed = {"crop_to_patches", "max_patches", "dtype"}
        return load_internvl3(model_id, device_map=device_map, **{k: v for k, v in kwargs.items() if k in allowed})
    raise ValueError(f"unsupported model id {model_id!r} (expected Qwen2.5-VL or InternVL3 -hf)")


__all__ = ["VLMBundle", "build_inputs", "build_prompt", "build_token_masks", "get_decoder_layers", "load_model"]
