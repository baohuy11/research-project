"""Dataset-agnostic pieces shared by the loaders and the VRR runner."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence, TypeVar

from PIL import Image

T = TypeVar("T")


@dataclass(frozen=True)
class EvalItem:
    """What the VRR runner needs for one sample, whatever the benchmark.

    question         : the full user text placed after the image. All of it is `txt_mask`,
                       e.g. question + options + answer instruction.
    assistant_prefix : text appended after the assistant header. t = -1 is its last token,
                       or the header's last token when it is empty.
    candidates       : {label: continuation}, the text the model would emit right after the prompt
                       for each answer. They are compared on their first token only.
    gold             : label of the correct / visually grounded candidate (None if undefined).
    meta             : extra per-sample fields copied into the output record.
    """

    uid: str
    image_path: Path
    question: str
    assistant_prefix: str
    candidates: dict[str, str]
    gold: str | None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        assert self.candidates, f"{self.uid}: no answer candidates"
        assert self.gold is None or self.gold in self.candidates, (
            f"{self.uid}: gold {self.gold!r} not among candidates {list(self.candidates)}"
        )


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def subsample(samples: Sequence[T], max_samples: int | None, seed: int) -> list[T]:
    """Seeded random subset that keeps the original order."""
    if max_samples is None or max_samples >= len(samples):
        return list(samples)
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(samples)), max_samples))
    return [samples[i] for i in idx]


def check_images_exist(paths: Sequence[Path], root: Path) -> None:
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} image files missing (first: {missing[0]}). "
            f"Run `python -m utils.download_data` for {root}?"
        )
