"""
Download the evaluation datasets into <data_dir>/<Name>/ in the layouts the loaders in
data_preparation/ expect.

    python -m utils.download_data --dataset all --data_dir data
    python -m utils.download_data --dataset pmc_vqa hallusionbench

Layouts produced:

    WhatIfVis/        jaagli/WhatIfVis (arXiv:2607.26326)
        <task>_<split>.jsonl
        images/<source>/<file>.jpg            # extracted from images.zip

    HallusionBench/   lmms-lab/HallusionBench (951 image + 178 non_image Yes/No questions)
        data/{image,non_image}-*.parquet      # raw snapshot
        image.jsonl, non_image.jsonl          # one row per question
        images/<row>.<ext>                    # one file per `image` row (non_image rows have none)

    PMC-VQA/          test-clean subset (2,000 A/B/C/D questions)
        test_clean.csv                        # question list + labels, from xmcmic/PMC-VQA
        test_clean.jsonl                      # one row per question, choices parsed
        images/<Figure_path>                  # streamed from the HF mirror hamzamooraj99/PMC-VQA-1

PMC-VQA note: the mirror only has train / validation / test (50,000). test-clean is the
2,000-question subset listed in xmcmic/PMC-VQA's test_clean.csv, so the labels come from that
CSV and only the images are taken from the mirror's `test` split (matched by Figure_path).
Streaming stops as soon as every needed figure has been found; already-saved images are reused
when the command is re-run.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

# ------------------------------------- Shared -------------------------------------


_IMAGE_EXT = {"PNG": ".png", "JPEG": ".jpg", "GIF": ".gif", "WEBP": ".webp", "BMP": ".bmp", "TIFF": ".tif"}


def _image_ext(data: bytes) -> str:
    with Image.open(io.BytesIO(data)) as im:
        fmt = im.format
    if fmt not in _IMAGE_EXT:
        raise ValueError(f"unsupported image format {fmt!r}")
    return _IMAGE_EXT[fmt]


def _write_atomic(path: Path, data: bytes) -> None:
    """Write via a temp file so an interrupted run never leaves a truncated image behind."""
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


# ------------------------------------- WhatIfVis -------------------------------------

WHATIFVIS_REPO = "jaagli/WhatIfVis"


def download_whatifvis(out_dir: Path, revision: str | None = None, **_) -> None:
    root = Path(snapshot_download(WHATIFVIS_REPO, repo_type="dataset", local_dir=out_dir, revision=revision))
    if not (root / "images").is_dir():
        with zipfile.ZipFile(root / "images.zip") as zf:
            zf.extractall(root)
    print(f"WhatIfVis ready at {root.resolve()}")


# ------------------------------------- HallusionBench -------------------------------------

HALLUSIONBENCH_REPO = "lmms-lab/HallusionBench"
HALLUSIONBENCH_SPLITS = ("image", "non_image")
HALLUSIONBENCH_ANSWER = {"1": "Yes", "0": "No"}  # gt_answer encoding in the lmms-lab release
HALLUSIONBENCH_FIELDS = (
    "category", "subcategory", "visual_input", "set_id", "figure_id", "sample_note",
    "question_id", "question", "gt_answer_details", "gt_answer", "filename", "image",
)  # fmt: skip


def download_hallusionbench(out_dir: Path, revision: str | None = None, **_) -> None:
    import pyarrow.parquet as pq  # installed with `datasets`

    root = Path(
        snapshot_download(
            HALLUSIONBENCH_REPO,
            repo_type="dataset",
            local_dir=out_dir,
            revision=revision,
            allow_patterns=["data/*.parquet", "README.md"],
        )
    )
    img_dir = root / "images"
    img_dir.mkdir(exist_ok=True)

    for split in HALLUSIONBENCH_SPLITS:
        files = sorted((root / "data").glob(f"{split}-*.parquet"))
        if not files:
            raise FileNotFoundError(f"no parquet files for split {split!r} under {root / 'data'}")

        n = 0
        with (root / f"{split}.jsonl").open("w") as fout:
            for file in files:
                pf = pq.ParquetFile(file)
                missing = [c for c in HALLUSIONBENCH_FIELDS if c not in pf.schema_arrow.names]
                if missing:
                    raise KeyError(f"{file}: missing columns {missing}")
                for batch in pf.iter_batches(batch_size=64):
                    for row in batch.to_pylist():
                        gt = str(row["gt_answer"]).strip()
                        if gt not in HALLUSIONBENCH_ANSWER:
                            raise ValueError(f"{split} row {n}: unexpected gt_answer {row['gt_answer']!r}")

                        rel = None
                        if split == "image":
                            img = row["image"]
                            if not img or not img.get("bytes"):
                                raise ValueError(f"{split} row {n}: no image bytes")
                            rel = f"images/{n:04d}{_image_ext(img['bytes'])}"
                            if not (root / rel).is_file():
                                _write_atomic(root / rel, img["bytes"])

                        key = "_".join(
                            str(row[k]) for k in ("category", "subcategory", "set_id", "figure_id", "question_id")
                        )
                        rec = {
                            "uid": f"hallusionbench/{split}/{n}",
                            "hb_key": key,  # official per-question id (for question-/figure-pair metrics)
                            "category": row["category"],
                            "subcategory": row["subcategory"],
                            "visual_input": str(row["visual_input"]),  # 0 none, 1 original, 2 edited
                            "set_id": str(row["set_id"]),
                            "figure_id": str(row["figure_id"]),
                            "question_id": str(row["question_id"]),
                            "sample_note": row["sample_note"],
                            "question": row["question"],
                            "gt_answer": HALLUSIONBENCH_ANSWER[gt],
                            "gt_answer_raw": gt,
                            "gt_answer_details": row["gt_answer_details"],
                            "filename": row["filename"],
                            "image": rel,
                        }
                        fout.write(json.dumps(rec) + "\n")
                        n += 1
        print(f"HallusionBench {split}: {n} questions -> {root / f'{split}.jsonl'}")
    print(f"HallusionBench ready at {root.resolve()}")


# --------------------------------------------------------------------------- PMC-VQA

PMC_CSV_REPO = "xmcmic/PMC-VQA"
PMC_CSV_FILE = "test_clean.csv"
PMC_MIRROR_REPO = "hamzamooraj99/PMC-VQA-1"
PMC_MIRROR_SPLIT = "test"
PMC_LETTERS = ("A", "B", "C", "D")
PMC_CSV_COLUMNS = ("Figure_path", "Question", "Answer", "Answer_label") + tuple(f"Choice {c}" for c in PMC_LETTERS)
_CHOICE_PREFIX = re.compile(r"^\s*([A-D])\s*[:.)]\s*")


def _clean_choice(letter: str, raw: str) -> str:
    """'A:CT scan' / ' A. CT scan' -> 'CT scan'. The letter in the prefix must match the column."""
    s = raw.strip()
    m = _CHOICE_PREFIX.match(s)
    if m:
        if m.group(1) != letter:
            raise ValueError(f"Choice {letter} starts with letter {m.group(1)!r}: {raw!r}")
        s = s[m.end():].strip()
    if not s:
        raise ValueError(f"empty Choice {letter}: {raw!r}")
    return s


def download_pmc_vqa(
    out_dir: Path,
    revision: str | None = None,
    mirror_revision: str | None = None,
    allow_missing: bool = False,
    **_,
) -> None:
    from datasets import Image as HFImage
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(
        hf_hub_download(PMC_CSV_REPO, PMC_CSV_FILE, repo_type="dataset", local_dir=out_dir, revision=revision)
    )
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing_cols = [c for c in PMC_CSV_COLUMNS if c not in (reader.fieldnames or [])]
        if missing_cols:
            raise KeyError(f"{csv_path}: missing columns {missing_cols} (found {reader.fieldnames})")
        rows = list(reader)
    print(f"{PMC_CSV_FILE}: {len(rows)} questions")

    needed = {r["Figure_path"].strip() for r in rows}
    bad = [fp for fp in needed if not fp or Path(fp).name != fp]
    if bad:
        raise ValueError(f"Figure_path values must be plain file names; got e.g. {bad[:3]}")

    img_dir = out_dir / "images"
    img_dir.mkdir(exist_ok=True)
    found = {fp for fp in needed if (img_dir / fp).is_file()}
    print(f"images already on disk: {len(found)}/{len(needed)}")

    if len(found) < len(needed):
        stream = load_dataset(PMC_MIRROR_REPO, split=PMC_MIRROR_SPLIT, streaming=True, revision=mirror_revision)
        stream = stream.select_columns(["Figure_path", "image"]).cast_column("image", HFImage(decode=False))
        n_seen = 0
        for ex in stream:
            n_seen += 1
            fp = ex["Figure_path"].strip()
            if fp in needed and fp not in found:
                img = ex["image"]
                if not img or not img.get("bytes"):
                    raise ValueError(f"mirror row {n_seen - 1} ({fp}) has no image bytes")
                _write_atomic(img_dir / fp, img["bytes"])
                found.add(fp)
                if len(found) == len(needed):
                    break
            if n_seen % 5000 == 0:
                print(f"  streamed {n_seen} mirror rows, found {len(found)}/{len(needed)} figures")
        print(f"streamed {n_seen} mirror rows, found {len(found)}/{len(needed)} figures")

    missing = sorted(needed - found)
    if missing:
        (out_dir / "missing_figures.txt").write_text("\n".join(missing) + "\n")
        msg = (
            f"{len(missing)} test-clean figures not found in {PMC_MIRROR_REPO}:{PMC_MIRROR_SPLIT} "
            f"(listed in {out_dir / 'missing_figures.txt'})"
        )
        if not allow_missing:
            raise RuntimeError(msg + "; pass --allow_missing to write test_clean.jsonl without them")
        print("WARNING: " + msg)

    n_written = 0
    with (out_dir / "test_clean.jsonl").open("w") as fout:
        for i, r in enumerate(rows):
            fp = r["Figure_path"].strip()
            if fp not in found:
                continue
            label = r["Answer_label"].strip()
            if label not in PMC_LETTERS:
                raise ValueError(f"row {i}: Answer_label {r['Answer_label']!r} not in {PMC_LETTERS}")
            rec = {
                "uid": f"pmc_vqa/test_clean/{i}",
                "figure_path": fp,
                "image": f"images/{fp}",
                "question": r["Question"].strip(),
                "choices": {c: _clean_choice(c, r[f"Choice {c}"]) for c in PMC_LETTERS},
                "choices_raw": {c: r[f"Choice {c}"] for c in PMC_LETTERS},
                "answer_label": label,
                "answer": r["Answer"].strip(),
            }
            fout.write(json.dumps(rec) + "\n")
            n_written += 1
    print(f"PMC-VQA test-clean: {n_written}/{len(rows)} questions -> {out_dir / 'test_clean.jsonl'}")


# --------------------------------------------------------------------------- CLI

DOWNLOADERS = {
    "whatifvis": ("WhatIfVis", download_whatifvis),
    "hallusionbench": ("HallusionBench", download_hallusionbench),
    "pmc_vqa": ("PMC-VQA", download_pmc_vqa),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", default=["all"], choices=[*DOWNLOADERS, "all"])
    ap.add_argument("--data_dir", type=Path, default=Path("data"), help="each dataset goes to <data_dir>/<Name>")
    ap.add_argument(
        "--revision",
        default=None,
        help="pin a dataset commit (only with a single --dataset; for pmc_vqa it pins xmcmic/PMC-VQA)",
    )
    ap.add_argument("--mirror_revision", default=None, help=f"pin a commit of {PMC_MIRROR_REPO}")
    ap.add_argument(
        "--allow_missing",
        action="store_true",
        help="PMC-VQA: write test_clean.jsonl even if some figures are missing from the mirror",
    )
    args = ap.parse_args()

    names = list(DOWNLOADERS) if "all" in args.dataset else list(dict.fromkeys(args.dataset))
    if args.revision is not None and len(names) != 1:
        raise SystemExit("--revision pins one repository; use it with a single --dataset")

    for name in names:
        dirname, fn = DOWNLOADERS[name]
        fn(
            args.data_dir / dirname,
            revision=args.revision,
            mirror_revision=args.mirror_revision,
            allow_missing=args.allow_missing,
        )


if __name__ == "__main__":
    main()
