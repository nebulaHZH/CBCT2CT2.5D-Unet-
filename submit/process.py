# -*- coding: utf-8 -*-
import pathlib
from typing import Dict

import SimpleITK as sitk

from base_algorithm import BaseSynthradAlgorithm
from algorithm import SctPredictor


class SynthradAlgorithm(BaseSynthradAlgorithm):
    """CBCT -> sCT with per-region U-Net++ models (AB / HN / TH).

    Each region has its own finetuned checkpoint. If a region file is missing
    we fall back to the joint model, so a partial upload still runs.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        base = "/opt/algorithm/models"
        weights = {}
        for r in ("AB", "HN", "TH"):
            p = f"{base}/{r}.pt"
            weights[r] = p if pathlib.Path(p).exists() else f"{base}/joint.pt"
        self.predictor = SctPredictor(weights=weights)

    def predict(self, input_dict: Dict[str, sitk.Image]) -> sitk.Image:
        assert list(input_dict.keys()) == ["image", "mask", "region"]

        region = input_dict["region"]
        if isinstance(region, dict):
            region = region.get("region") or region.get("label") or ""
        region = str(region).strip().upper()
        print("Scan region: ", region, flush=True)

        return self.predictor.run(input_dict["image"], input_dict["mask"], region)


if __name__ == "__main__":
    SynthradAlgorithm().process()
