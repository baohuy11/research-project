"""Single-pass last-token VRR on WhatIfVis / HallusionBench / PMC-VQA (per-sample scores).

    python -m utils.eval.run_vrr --dataset whatifvis \
        --model_id Qwen/Qwen2.5-VL-3B-Instruct --max_samples 500

    python -m utils.eval.run_vrr --dataset hallusionbench --model_id Qwen/Qwen2.5-VL-7B-Instruct
    python -m utils.eval.run_vrr --dataset pmc_vqa --model_id OpenGVLab/InternVL3-8B-hf

Per sample, ONE forward pass (use_cache=False, logits_to_keep=1) gives:
  * per-layer VRR scalars at t = -1 (mag, proj_{vis,txt,sys}, surv, attn_mass_*, norms, ...)
  * post-VIP and all-layer aggregates
  * a first-token prediction among the dataset's answer candidates, read off the same logits:
      whatifvis      : {context, prior}; gold = context  (approximates PairAcc-style labels)
      hallusionbench : {Yes, No};        gold = gt_answer
      pmc_vqa        : {A, B, C, D};     gold = answer_label
    `pred` is the candidate whose first token has the highest log-prob; it is None when two
    candidates share a first token (prediction undefined at one token).
Outputs: <out_dir>/<dataset>/<run_name>/samples.jsonl and meta.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch
import transformers

from data_preparation import DATASETS, WHATIFVIS_TASKS, EvalItem, load_eval_dataset
from data_preparation.common import load_rgb
from models import build_inputs, get_decoder_layers, load_model
from utils.vrr import LastTokenVRRRecorder, aggregate_layers, post_vip_layer_range

AGG_METRICS = ("mag", "proj_vis", "proj_txt", "proj_sys", "surv", "attn_mass_vis", "cos_vis_mlp")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # model
    ap.add_argument("--model_id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--device_map", default="cuda:0", help='"cuda:0", or "auto" to shard over both GPUs')
    ap.add_argument("--min_pixels", type=int, default=None, help="Qwen2.5-VL only")
    ap.add_argument("--max_pixels", type=int, default=None, help="Qwen2.5-VL only (e.g. 1003520 = 1280*28*28)")
    ap.add_argument("--crop_to_patches", action=argparse.BooleanOptionalAction, default=None, help="InternVL only")
    ap.add_argument("--max_patches", type=int, default=None, help="InternVL only")
    # data
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--data_root", type=Path, default=None, help="default: DATASETS[<dataset>].default_root")
    ap.add_argument("--split", default=None, help="default: whatifvis=test, hallusionbench=image, pmc_vqa=test_clean")
    ap.add_argument("--tasks", nargs="+", default=None, choices=WHATIFVIS_TASKS, help="whatifvis only")
    ap.add_argument("--max_samples", type=int, default=None, help="seeded random subset; default: all samples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--answer_prefix",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="whatifvis only: append the response_template prefix (e.g. 'Count:') after the assistant "
        "header, so t=-1 is the token right before the answer",
    )
    # VRR
    ap.add_argument("--post_vip_start_frac", type=float, default=0.6)
    ap.add_argument("--recon_rtol", type=float, default=0.05, help="max rel. error of the Δattn reconstruction")
    # output
    ap.add_argument("--out_dir", type=Path, default=Path("results/vrr"))
    ap.add_argument("--run_name", default=None)
    return ap.parse_args()


def first_token_id(tokenizer, text: str) -> int | None:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return ids[0] if ids else None


def score_candidates(tokenizer, item: EvalItem, logits_last: torch.Tensor) -> dict:
    """First-token log-probs of each answer candidate, the argmax prediction, and correctness."""
    logp = torch.log_softmax(logits_last.float(), dim=-1)  # [V]
    top_id = int(logp.argmax())
    first = {name: first_token_id(tokenizer, text) for name, text in item.candidates.items()}
    ids = list(first.values())

    out = {
        "top1_token": tokenizer.convert_ids_to_tokens(top_id),
        "top1_in_candidates": top_id in ids,
        "cand_first_token": {n: (tokenizer.convert_ids_to_tokens(i) if i is not None else None) for n, i in first.items()},
        "cand_logp_first": {n: (float(logp[i]) if i is not None else None) for n, i in first.items()},
        "gold": item.gold,
        "pred": None,
        "correct": None,
    }
    if all(i is not None for i in ids) and len(set(ids)) == len(ids):
        pred = max(first, key=lambda n: out["cand_logp_first"][n])
        out["pred"] = pred
        if item.gold is not None:
            out["correct"] = pred == item.gold
    return out


def main() -> None:
    args = parse_args()
    transformers.set_seed(args.seed)
    if args.dataset != "whatifvis" and not args.answer_prefix:
        print("note: --no-answer_prefix only affects whatifvis")

    dataset = load_eval_dataset(
        args.dataset,
        root=args.data_root,
        split=args.split,
        max_samples=args.max_samples,
        seed=args.seed,
        tasks=args.tasks,
    )
    split = args.split or DATASETS[args.dataset].default_split

    n_tag = "all" if args.max_samples is None else str(args.max_samples)
    run_name = args.run_name or f"{args.model_id.split('/')[-1]}_{split}_n{n_tag}_s{args.seed}"
    out_dir = args.out_dir / args.dataset / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_model(
        args.model_id,
        device_map=args.device_map,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        crop_to_patches=args.crop_to_patches,
        max_patches=args.max_patches,
    )
    layers, layer_path = get_decoder_layers(bundle.model)
    num_layers = len(layers)
    post_vip = post_vip_layer_range(num_layers, args.post_vip_start_frac)
    all_layers = range(num_layers)

    meta = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "dataset": args.dataset,
        "split": split,
        "data_root": str(dataset.root),
        "model_family": bundle.family,
        "decoder_layer_path": layer_path,
        "num_layers": num_layers,
        "post_vip_layers": [post_vip.start, post_vip.stop - 1],
        "image_token_id": bundle.image_token_id,
        "processor_call_kwargs": bundle.processor_call_kwargs,
        "n_samples": len(dataset),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
        },
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("dataset", "split", "model_family", "num_layers", "post_vip_layers")}))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    times = []
    n_correct = n_defined = 0
    with LastTokenVRRRecorder(layers, recon_rtol=args.recon_rtol) as rec, (out_dir / "samples.jsonl").open("w") as fout:
        for i, sample in enumerate(dataset):
            item = sample.eval_item(use_answer_prefix=args.answer_prefix)
            image = load_rgb(item.image_path)
            inputs, masks, prompt = build_inputs(bundle, image, item.question, assistant_prefix=item.assistant_prefix)

            rec.set_masks(masks)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = bundle.model(**inputs, use_cache=False, logits_to_keep=1)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            times.append(dt)

            per_layer = rec.collect()  # {metric: [L floats]}
            logits_last = out.logits[0, -1]  # [V]
            scores = score_candidates(bundle.tokenizer, item, logits_last)
            if scores["correct"] is not None:
                n_defined += 1
                n_correct += int(scores["correct"])

            record = {
                "uid": item.uid,
                "dataset": args.dataset,
                "image": str(item.image_path.relative_to(dataset.root)),
                "question": item.question,
                "assistant_prefix": item.assistant_prefix,
                **item.meta,
                **masks.counts(),
                "forward_sec": dt,
                "max_recon_rel_err": max(per_layer["recon_rel_err"]),
                **scores,
                "agg_post_vip": {m: aggregate_layers(per_layer[m], post_vip) for m in AGG_METRICS},
                "agg_all": {m: aggregate_layers(per_layer[m], all_layers) for m in AGG_METRICS},
                "per_layer": per_layer,
            }
            fout.write(json.dumps(record) + "\n")
            fout.flush()

            if i < 3 or (i + 1) % 50 == 0:
                print(
                    f"[{i + 1}/{len(dataset)}] {item.uid} N={record['n_tokens']} vis={record['n_vis']} "
                    f"txt={record['n_txt']} fwd={dt:.3f}s recon_err={record['max_recon_rel_err']:.2e} "
                    f"pred={scores['pred']} gold={scores['gold']} "
                    f"proj_vis(postVIP)={record['agg_post_vip']['proj_vis']:.3f} "
                    f"surv(postVIP)={record['agg_post_vip']['surv']:.3f}"
                )
            if i == 0:
                print("first prompt:")
                print(prompt)

    summary = {
        "n": len(times),
        "first_token_acc": n_correct / n_defined if n_defined else None,
        "n_pred_defined": n_defined,
        "mean_forward_sec": sum(times) / max(len(times), 1),
        "mean_forward_sec_excl_first": sum(times[1:]) / max(len(times) - 1, 1),
        "peak_mem_gb": [torch.cuda.max_memory_allocated(i) / 1024**3 for i in range(torch.cuda.device_count())],
    }
    meta["summary"] = summary
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_dir / 'samples.jsonl'}")


if __name__ == "__main__":
    main()
