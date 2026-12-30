# -*- coding: utf-8 -*-
"""organ_vocab.py — Exact SynthRAD2025 official TotalSegmentator organ classes & compact remapping."""
from __future__ import annotations

import numpy as np

# Verbatim from official SynthRAD2025 segmentation_metrics.py / scripts/seg_metrics.py
CLASSES_TO_USE: dict[str, list[int]] = {
    "AB": [2, 3, 5, 6, *range(10, 15), *range(26, 51), 51, 79, *range(92, 116), 116],
    "HN": [15, 16, 17, *range(26, 51), 79, 90, 91],
    "TH": [2, 3, 5, 6, *range(10, 15), *range(26, 51), 51, 79, *range(92, 116), 116],
}

ALL_OFFICIAL_IDS: list[int] = sorted(
    set(CLASSES_TO_USE["AB"]) | set(CLASSES_TO_USE["HN"]) | set(CLASSES_TO_USE["TH"])
)
NUM_CLASSES: int = len(ALL_OFFICIAL_IDS) + 1  # 0 = background/other, 1..66 = official organs

# Fast lookup table: raw TotalSegmentator id (0..255) -> compact id (0..NUM_CLASSES-1)
RAW_TO_COMPACT_LUT = np.zeros((256,), dtype=np.uint8)
for _compact_idx, _raw_id in enumerate(ALL_OFFICIAL_IDS, start=1):
    RAW_TO_COMPACT_LUT[int(_raw_id)] = _compact_idx

COMPACT_TO_RAW: list[int] = [0] + list(ALL_OFFICIAL_IDS)


def remap_to_compact(seg_raw: np.ndarray) -> np.ndarray:
    return RAW_TO_COMPACT_LUT[np.clip(seg_raw.astype(np.int32), 0, 255)]
