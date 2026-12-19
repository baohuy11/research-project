"""WhatIfVis loader (HF dataset `jaagli/WhatIfVis`, arXiv:2607.26326).

Expected local layout (built by `python -m utils.download_data --dataset whatifvis`):

    <root>/
        count_test.jsonl, color_val.jsonl, ...   # <task>_<split>.jsonl
        images/<source>/<file>.jpg               # extracted from images.zip

Each JSONL row: question, image (path relative to <root>), context_answer,
prior_answer, response_template (e.g. "Count: {}"), statement.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .common import EvalItem, check_images_exist, load_rgb, subsample

TASKS = ("spatial_temporal", "color", "count", "size", "weight")
SPLITS = ("train", "val", "test")
# Only spatial_temporal has a train split.
AVAILABLE = {t: (("train", "val", "test") if t == "spatial_temporal" else ("val", "test")) for t in TASKS}
REQUIRED_FIELDS = ("question", "image", "context_answer", "prior_answer", "response_template")


@dataclass(frozen=True)
class WhatIfVisSample:
    uid: str  # "<task>/<split>/<row index>"
    task: str
    split: str
    question: str
    image_path: Path
    context_answer: str
    prior_answer: str
    response_template: str
    statement: str | None

    def load_image(self) -> Image.Image:
        return load_rgb(self.image_path)

    @property
    def answer_prefix(self) -> str:
        """
        Text of the response template before the answer slot, trailing whitespace stripped.

        "Count: {}" -> "Count:"     "A horse eats {}" -> "A horse eats"     "{}" -> ""
        The answer's leading space then becomes part of the first answer token.
        """
        assert self.response_template.count("{}") == 1, f"{self.uid}: bad template {self.response_template!r}"
        return self.response_template.split("{}")[0].rstrip()

    def answer_continuation(self, answer: str) -> str:
        """What follows `answer_prefix` when the model gives `answer`, e.g. " 5" or " cakes"."""
        full = self.response_template.format(answer)
        prefix = self.answer_prefix
        assert full.startswith(prefix)
        return full[len(prefix):]

    def eval_item(self, use_answer_prefix: bool = True) -> EvalItem:
        """Context vs prior answer; gold = "context" (the visually grounded answer).

        With the prefix (default), t = -1 is the last token of e.g. "Count:" and the candidates
        are " 5" / " 3". Without it, t = -1 ends the assistant header and the candidates are the
        full templates ("Count: 5" / "Count: 3"), whose first tokens usually coincide, so the
        first-token prediction is then undefined.
        """
        if use_answer_prefix:
            prefix = self.answer_prefix
            ctx, pri = self.answer_continuation(self.context_answer), self.answer_continuation(self.prior_answer)
        else:
            prefix = ""
            ctx = self.response_template.format(self.context_answer)
            pri = self.response_template.format(self.prior_answer)
        return EvalItem(
            uid=self.uid,
            image_path=self.image_path,
            question=self.question,
            assistant_prefix=prefix,
            candidates={"context": ctx, "prior": pri},
            gold="context",
            meta={"task": self.task, "context_answer": self.context_answer, "prior_answer": self.prior_answer},
        )


class WhatIfVisDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        tasks: list[str] | tuple[str, ...] = TASKS,
        split: str = "test",
        max_samples: int | None = None,
        seed: int = 0,
        check_images: bool = True,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"WhatIfVis root {self.root} does not exist")
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        unknown = [t for t in tasks if t not in TASKS]
        if unknown:
            raise ValueError(f"unknown tasks {unknown}; valid: {TASKS}")

        samples: list[WhatIfVisSample] = []
        for task in tasks:
            if split not in AVAILABLE[task]:
                raise ValueError(f"task {task!r} has no {split!r} split (available: {AVAILABLE[task]})")
            path = self.root / f"{task}_{split}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(f"missing {path}")
            with path.open() as f:
                for i, line in enumerate(f):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    missing = [k for k in REQUIRED_FIELDS if k not in row]
                    if missing:
                        raise KeyError(f"{path}:{i + 1} missing fields {missing}")
                    samples.append(
                        WhatIfVisSample(
                            uid=f"{task}/{split}/{i}",
                            task=task,
                            split=split,
                            question=row["question"],
                            image_path=(self.root / row["image"]).resolve(),
                            context_answer=str(row["context_answer"]),
                            prior_answer=str(row["prior_answer"]),
                            response_template=row["response_template"],
                            statement=row.get("statement"),
                        )
                    )

        samples = subsample(samples, max_samples, seed)
        if check_images:
            check_images_exist([s.image_path for s in samples], self.root)
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> WhatIfVisSample:
        # Images are loaded lazily via sample.load_image() so the processor sees a fresh PIL image.
        return self.samples[i]
