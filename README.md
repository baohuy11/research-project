# Single-Pass Visual Residual Ratio (VRR) for VLMs

VRR measures whether a vision-language model's decision token (`t = -1`) actually uses the
image or is overwritten by language priors. It does this in **one forward pass per sample**.
The attention update at `t = -1` is split exactly into an image part, a question part and a
system part (`Δh_vis`, `Δh_txt`, `Δh_sys`), and the three VRR scores are computed from them
at every decoder layer:

| Metric      | Formula                                         | Reads as                                 |
|-------------|-------------------------------------------------|------------------------------------------|
| `mag`       | ‖Δh_vis‖ / (‖Δh_vis‖ + ‖Δh_txt‖)                | how strong the visual signal is          |
| `proj_vis`  | ⟨Δh_vis, Δh_Attn⟩ / ‖Δh_Attn‖²                  | share of the attention update from image |
| `surv`      | cos(Δh_vis, Δh_Attn + Δh_MLP)                   | whether the visual part survives the MLP |

See `research_ideal/plan.md` for the full method and roadmap.

## Pipeline

```
Step 0 (setup)        Step 1 (data)                    Step 2 (VRR)
────────────────      ─────────────────────────        ──────────────────────────────────
Install deps,         Download + convert:              For each model x dataset, one
check torch /           • WhatIfVis (counterfactual)   forward pass per sample with VRR
transformers >= 5,      • HallusionBench (Yes/No)      hooks on every decoder layer.
GPUs, bf16              • PMC-VQA test-clean (MCQ)     Writes per-layer VRR + first-token
                                                       answer prediction per sample.
scripts/setup_env.sh  scripts/download_data.sh         scripts/run_vrr_all.sh / run_vrr_one.sh
```

## Repository layout

```
data_preparation/     # dataset loaders -> common EvalItem (question, candidates, gold)
├── common.py         #   EvalItem, subsampling, image helpers
├── whatifvis.py      #   context vs prior answer (gold = context)
├── hallusionbench.py #   Yes / No
└── pmc_vqa.py        #   A / B / C / D
models/               # model loaders (SDPA, bf16) + prompt building + vis/txt/sys token masks
├── common.py
├── qwen25_vl.py      #   Qwen/Qwen2.5-VL-{3B,7B}-Instruct
└── internvl3.py      #   OpenGVLab/InternVL3-{1B,2B,8B}-hf
utils/
├── download_data.py  # downloads + converts all datasets
├── vrr/              # O(N) last-token hooks (hooks.py), masks.py, metric math (metrics.py)
└── eval/run_vrr.py   # the VRR runner (any model x dataset)
scripts/
├── setup_env.sh      # pip install + environment check
├── download_data.sh  # all datasets -> data/
├── run_vrr_one.sh    # one model on one dataset
├── run_vrr_all.sh    # 5 models x 3 datasets on 2 GPUs
└── _common.sh        # shared helpers (GPU free-memory check)
research_ideal/       # plan, rules, papers (not code)
```

## Quick start (on the GPU machine)

Run everything from the repository root.

```bash
conda activate research

# 0. install requirements into the active env and check it
bash scripts/setup_env.sh

# 1. data -> data/WhatIfVis, data/HallusionBench, data/PMC-VQA
bash scripts/download_data.sh

# 2a. smoke test: 20 samples for every model x dataset (~minutes once weights are cached)
MAX_SAMPLES=20 bash scripts/run_vrr_all.sh

# 2b. full run, survives SSH disconnects
nohup bash scripts/run_vrr_all.sh > logs/run_vrr_all.out 2>&1 &
tail -f logs/run_vrr_all.out
```

Single runs:

```bash
bash scripts/run_vrr_one.sh Qwen/Qwen2.5-VL-3B-Instruct hallusionbench --max_samples 20
GPU=1 bash scripts/run_vrr_one.sh OpenGVLab/InternVL3-8B-hf pmc_vqa
```

### GPUs must be free

Each run needs one RTX 3090 with **at least ~20 GB free** (the 7B/8B models are ~16.6 GB in
bf16). The scripts check this first and stop with a list of the processes using GPU memory.
**If a vLLM server is running on the GPUs (it reserves ~23.5 GB per card), stop it before
running VRR.** Override with `MIN_FREE_MIB=<MiB>` or `SKIP_GPU_CHECK=1`.

### Settings (environment variables)

| Variable          | Default    | Used by            | Meaning                                       |
|-------------------|------------|--------------------|-----------------------------------------------|
| `PYTHON`          | `python`   | all                | interpreter of the active env                 |
| `DATA_DIR`        | `data`     | download_data.sh   | where datasets are written                    |
| `GPU_A`, `GPU_B`  | `0`, `1`   | run_vrr_all.sh     | GPU for each job queue                        |
| `GPU`             | `0`        | run_vrr_one.sh     | GPU for the single run                        |
| `MAX_SAMPLES`     | all        | run_vrr_all.sh     | seeded random subset per dataset              |
| `SEED`            | `0`        | run scripts        | subset + torch seed                           |
| `QWEN_MAX_PIXELS` | `1003520`  | run scripts        | caps Qwen2.5-VL at 1280 visual tokens         |
| `LOG_DIR`         | `logs/vrr` | run scripts        | per-run logs                                  |
| `MIN_FREE_MIB`    | `20000`    | run scripts        | free-memory threshold for the GPU check       |

`run_vrr_all.sh` splits the work into two queues, one per GPU:

| GPU     | Models (each runs whatifvis → hallusionbench → pmc_vqa)                   |
|---------|---------------------------------------------------------------------------|
| `GPU_A` | Qwen2.5-VL-7B-Instruct, InternVL3-1B-hf                                   |
| `GPU_B` | InternVL3-8B-hf, Qwen2.5-VL-3B-Instruct, InternVL3-2B-hf                  |

A failed run is logged and the queue moves on; the script exits non-zero if any run failed.

## Datasets

| Name             | Source                                                        | Used split          | Samples | Answers              |
|------------------|---------------------------------------------------------------|---------------------|---------|----------------------|
| `whatifvis`      | `jaagli/WhatIfVis`                                            | `test`              | part of 3,049 total | context vs prior     |
| `hallusionbench` | `lmms-lab/HallusionBench`                                     | `image`             | 951     | Yes / No             |
| `pmc_vqa`        | `xmcmic/PMC-VQA` `test_clean.csv` + images from `hamzamooraj99/PMC-VQA-1` | `test_clean` | 2,000   | A / B / C / D        |

- HallusionBench's 178 `non_image` questions are downloaded but not run, because VRR needs image tokens.
- The PMC-VQA mirror has no test-clean split. The labels come from the original
  `test_clean.csv`, and only the images are taken from the mirror's `test` split, matched
  by `Figure_path`.

Layout after `scripts/download_data.sh`:

```
data/
├── WhatIfVis/        <task>_<split>.jsonl, images/
├── HallusionBench/   image.jsonl, non_image.jsonl, images/, data/*.parquet
└── PMC-VQA/          test_clean.csv, test_clean.jsonl, images/
```

## Outputs

```
results/vrr/<dataset>/<model>_<split>_n<N|all>_s<seed>/
├── meta.json       # args, model/layer info, versions, GPUs, summary (first-token acc, timing, peak mem)
└── samples.jsonl   # one line per sample
logs/vrr/<model>_<dataset>.log
```

Each line of `samples.jsonl` contains:
- `uid` and the dataset-specific fields (`task`, `category`, `answer_label`, ...).
- Token counts: `n_tokens`, `n_vis`, `n_txt`, `n_sys`.
- The first-token answer: `cand_logp_first`, `pred`, `gold`, `correct`, `top1_token`, `top1_in_candidates`.
- `agg_post_vip` and `agg_all`: VRR metrics averaged over layers `[⌊0.6L⌋, L)` and over all layers.
- `per_layer`: every metric for each decoder layer.
- `max_recon_rel_err`: how far the hook's reconstruction of the attention output is from the real one.

## Troubleshooting

- **`CUDA out of memory`**: another process holds the GPU (see `nvidia-smi`), or a Qwen image
  is very large. Lower `QWEN_MAX_PIXELS`, e.g. `501760` (640 tokens).
- **`reconstruction error ... > recon_rtol`**: the hook's recomputed attention doesn't match
  the model's real one, usually because of a transformers version change. Check
  `transformers >= 5` with `CHECK_ONLY=1 bash scripts/setup_env.sh`.
- **`has no apply_rotary_pos_emb`**: transformers is too old. Upgrade it to 5 or newer.
- **PMC-VQA `figures not found in ... mirror`**: the missing figures are listed in
  `data/PMC-VQA/missing_figures.txt`. Re-run with
  `bash scripts/download_data.sh --dataset pmc_vqa --allow_missing` to go on without them.
- Model weights (~40 GB for all 5) go to the Hugging Face cache (`~/.cache/huggingface`). Set
  `HF_HOME=/path/with/space` before running to put them on another disk.
