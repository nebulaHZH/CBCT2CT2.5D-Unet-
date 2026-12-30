# -*- coding: utf-8 -*-
import os
import pathlib
from typing import Dict

import SimpleITK as sitk

from base_algorithm import BaseSynthradAlgorithm
from algorithm import Hetero6ViewSctPredictor


class SynthradAlgorithm(BaseSynthradAlgorithm):
    """Hardened v9 Heterogeneous 6-View Tri-Planar ({SE-ResNeXt-50, SA-ConvNeXt-2.5D} x 3 planes)
    + 5-fold AnatGate-3DRefiner. Zero teacher dependencies at inference."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        model_dir = pathlib.Path(os.environ.get("HRV9_MODEL_DIR", "/opt/algorithm/models"))
        ref_dir = model_dir / "refiner"
        refiner_ckpts = sorted(ref_dir.glob("fold*_best.pt"))
        if len(refiner_ckpts) != 5:
            raise FileNotFoundError(
                f"Expected 5 refiner fold checkpoints in {ref_dir}, found {len(refiner_ckpts)}: "
                f"{[p.name for p in refiner_ckpts]}"
            )
        view_specs = [
            ("se_axial", "axial", model_dir / "se_axial.pt"),
            ("se_coronal", "coronal", model_dir / "se_coronal.pt"),
            ("se_sagittal", "sagittal", model_dir / "se_sagittal.pt"),
            ("sa_axial", "axial", model_dir / "sa_axial.pt"),
            ("sa_coronal", "coronal", model_dir / "sa_coronal.pt"),
            ("sa_sagittal", "sagittal", model_dir / "sa_sagittal.pt"),
        ]
        print(
            f"[v9-hetero6] model_dir={model_dir} views={[t for t, _, _ in view_specs]} "
            f"refiners={[p.name for p in refiner_ckpts]}",
            flush=True,
        )
        self.predictor = Hetero6ViewSctPredictor(
            view_specs=view_specs,
            refiner_ckpts=refiner_ckpts,
            slice_stride=2,
            keep_on_cpu=True,
        )

    def predict(self, input_dict: Dict[str, sitk.Image]) -> sitk.Image:
        if "image" not in input_dict or "mask" not in input_dict:
            raise KeyError(f"Missing required keys in input_dict: {list(input_dict.keys())}")
        region = input_dict.get("region", "")
        if isinstance(region, dict):
            region = region.get("region") or region.get("label") or region.get("anatomy") or ""
        region = str(region).strip().upper()
        print("Scan region:", region, flush=True)
        return self.predictor.run(input_dict["image"], input_dict["mask"], region)


if __name__ == "__main__":
    SynthradAlgorithm().process()
