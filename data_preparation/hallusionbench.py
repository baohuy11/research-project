"""HallusionBench loader (HF dataset `lmms-lab/HallusionBench`), Yes/No questions.

Expected local layout (built by `python -m utils.download_data --dataset hallusionbench`):

    <root>/
        image.jsonl, non_image.jsonl
        images/<row>.<ext>

Splits: `image` (951 questions, visual_input 1 = original figure, 2 = edited figure) and
`non_image` (178 text-only questions). VRR needs image tokens, so only `image` can be run
through the VRR runner; `non_image` is loadable for other analyses.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .common import EvalItem, check_images_exist, load_rgb, subsample

SPLITS = ("image", "non_image")
ANSWERS = ("Yes", "No")
PROMPT_SUFFIX = "\nAnswer the question using a single word: Yes or No."
REQUIRED_FIELDS = ("uid", "question", "gt_answer", "image", "category", "subcategory", "visual_input")


@dataclass(frozen=True)
class HallusionBenchSample:
    uid: str  # "hallusionbench/<split>/<row>"
    split: str
    hb_key: str  # category_subcategory_setid_figureid_questionid
    category: str  # "VD" (visual dependent) | "VS" (visual supplement)
    subcategory: str
    visual_input: str  # "0" none, "1" original, "2" edited
    set_id: str
    figure_id: str
    question_id: str
    question: str
    gt_answer: str  # "Yes" | "No"
    image_path: Path | None

    def load_image(self) -> Image.Image:
        if self.image_path is None:
            raise ValueError(f"{self.uid} has no image")
        return load_rgb(self.image_path)

    def eval_item(self, use_answer_prefix: bool = True) -> EvalItem:
        """Yes/No candidates scored at the token after the assistant header (no answer prefix)."""
        del use_answer_prefix  # no response template in HallusionBench
        if self.image_path is None:
            raise ValueError(f"{self.uid}: non_image questions have no image tokens; VRR is undefined")
        return EvalItem(
            uid=self.uid,
            image_path=self.image_path,
            question=self.question.strip() + PROMPT_SUFFIX,
            assistant_prefix="",
            candidates={a: a for a in ANSWERS},
            gold=self.gt_answer,
            meta={
                "hb_key": self.hb_key,
                "category": self.category,
                "subcategory": self.subcategory,
                "visual_input": self.visual_input,
                "set_id": self.set_id,
                "figure_id": self.figure_id,
                "question_id": self.question_id,
                "gt_answer": self.gt_answer,
            },
        )


class HallusionBenchDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "image",
        max_samples: int | None = None,
        seed: int = 0,
        check_images: bool = True,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        path = self.root / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}; run `python -m utils.download_data --dataset hallusionbench`")

        samples: list[HallusionBenchSample] = []
        with path.open() as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                row = json.loads(line)
                missing = [k for k in REQUIRED_FIELDS if k not in row]
                if missing:
                    raise KeyError(f"{path}:{i + 1} missing fields {missing}")
                if row["gt_answer"] not in ANSWERS:
                    raise ValueError(f"{path}:{i + 1} gt_answer {row['gt_answer']!r} not in {ANSWERS}")
                if (row["image"] is None) != (split == "non_image"):
                    raise ValueError(f"{path}:{i + 1} image={row['image']!r} inconsistent with split {split!r}")
                samples.append(
                    HallusionBenchSample(
                        uid=row["uid"],
                        split=split,
                        hb_key=row.get("hb_key", ""),
                        category=row["category"],
                        subcategory=row["subcategory"],
                        visual_input=str(row["visual_input"]),
                        set_id=str(row.get("set_id", "")),
                        figure_id=str(row.get("figure_id", "")),
                        question_id=str(row.get("question_id", "")),
                        question=row["question"],
                        gt_answer=row["gt_answer"],
                        image_path=(self.root / row["image"]).resolve() if row["image"] else None,
                    )
                )

        samples = subsample(samples, max_samples, seed)
        if check_images and split == "image":
            check_images_exist([s.image_path for s in samples], self.root)
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> HallusionBenchSample:
        return self.samples[i]
