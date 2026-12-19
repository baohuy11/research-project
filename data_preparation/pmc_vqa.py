"""PMC-VQA test-clean loader (2,000 four-option multiple-choice questions).

Expected local layout (built by `python -m utils.download_data --dataset pmc_vqa`):

    <root>/
        test_clean.csv          # original list from xmcmic/PMC-VQA
        test_clean.jsonl        # parsed rows: question, choices{A..D}, answer_label, image
        images/<Figure_path>    # streamed from hamzamooraj99/PMC-VQA-1 (test split)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .common import EvalItem, check_images_exist, load_rgb, subsample

SPLITS = ("test_clean",)
LETTERS = ("A", "B", "C", "D")
ANSWER_INSTRUCTION = "Answer with the option's letter from the given choices directly."
REQUIRED_FIELDS = ("uid", "figure_path", "image", "question", "choices", "answer_label")


@dataclass(frozen=True)
class PMCVQASample:
    uid: str  # "pmc_vqa/test_clean/<csv row>"
    figure_path: str
    question: str
    choices: dict[str, str]  # {"A": ..., "B": ..., "C": ..., "D": ...}
    answer_label: str  # "A".."D"
    answer: str
    image_path: Path

    def load_image(self) -> Image.Image:
        return load_rgb(self.image_path)

    @property
    def prompt_text(self) -> str:
        options = "\n".join(f"{c}. {self.choices[c]}" for c in LETTERS)
        return f"{self.question}\n{options}\n{ANSWER_INSTRUCTION}"

    def eval_item(self, use_answer_prefix: bool = True) -> EvalItem:
        """Letter candidates scored at the token after the assistant header (no answer prefix)."""
        del use_answer_prefix  # no response template in PMC-VQA
        return EvalItem(
            uid=self.uid,
            image_path=self.image_path,
            question=self.prompt_text,
            assistant_prefix="",
            candidates={c: c for c in LETTERS},
            gold=self.answer_label,
            meta={"figure_path": self.figure_path, "answer_label": self.answer_label, "answer": self.answer},
        )


class PMCVQADataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "test_clean",
        max_samples: int | None = None,
        seed: int = 0,
        check_images: bool = True,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        path = self.root / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}; run `python -m utils.download_data --dataset pmc_vqa`")

        samples: list[PMCVQASample] = []
        with path.open() as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                row = json.loads(line)
                missing = [k for k in REQUIRED_FIELDS if k not in row]
                if missing:
                    raise KeyError(f"{path}:{i + 1} missing fields {missing}")
                if set(row["choices"]) != set(LETTERS):
                    raise ValueError(f"{path}:{i + 1} choices keys {sorted(row['choices'])} != {LETTERS}")
                if row["answer_label"] not in LETTERS:
                    raise ValueError(f"{path}:{i + 1} answer_label {row['answer_label']!r} not in {LETTERS}")
                samples.append(
                    PMCVQASample(
                        uid=row["uid"],
                        figure_path=row["figure_path"],
                        question=row["question"],
                        choices={c: row["choices"][c] for c in LETTERS},
                        answer_label=row["answer_label"],
                        answer=row.get("answer", ""),
                        image_path=(self.root / row["image"]).resolve(),
                    )
                )

        samples = subsample(samples, max_samples, seed)
        if check_images:
            check_images_exist([s.image_path for s in samples], self.root)
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> PMCVQASample:
        return self.samples[i]
