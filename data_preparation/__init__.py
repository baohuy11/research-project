"""Evaluation datasets. Each dataset yields samples with `.eval_item(use_answer_prefix) -> EvalItem`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .common import EvalItem
from .hallusionbench import HallusionBenchDataset
from .pmc_vqa import PMCVQADataset
from .whatifvis import TASKS as WHATIFVIS_TASKS
from .whatifvis import WhatIfVisDataset


@dataclass(frozen=True)
class DatasetSpec:
    cls: type
    default_root: Path  # matches utils/download_data.py with --data_dir data
    vrr_splits: tuple[str, ...]  # splits that have an image for every sample
    default_split: str


DATASETS: dict[str, DatasetSpec] = {
    "whatifvis": DatasetSpec(WhatIfVisDataset, Path("data/WhatIfVis"), ("train", "val", "test"), "test"),
    "hallusionbench": DatasetSpec(HallusionBenchDataset, Path("data/HallusionBench"), ("image",), "image"),
    "pmc_vqa": DatasetSpec(PMCVQADataset, Path("data/PMC-VQA"), ("test_clean",), "test_clean"),
}


def load_eval_dataset(
    name: str,
    root: str | Path | None = None,
    split: str | None = None,
    max_samples: int | None = None,
    seed: int = 0,
    tasks: list[str] | tuple[str, ...] | None = None,
):
    """Build a dataset by name. `tasks` applies to WhatIfVis only."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; valid: {list(DATASETS)}")
    spec = DATASETS[name]
    split = split or spec.default_split
    if split not in spec.vrr_splits:
        raise ValueError(f"{name}: split {split!r} cannot be used for VRR (valid: {spec.vrr_splits})")
    kwargs = {}
    if tasks is not None:
        if name != "whatifvis":
            raise ValueError("--tasks only applies to whatifvis")
        kwargs["tasks"] = tasks
    return spec.cls(root or spec.default_root, split=split, max_samples=max_samples, seed=seed, **kwargs)


__all__ = ["DATASETS", "EvalItem", "WHATIFVIS_TASKS", "load_eval_dataset"]
