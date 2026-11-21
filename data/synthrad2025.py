"""dataset.py — SynthRad2025 dataset class."""
from __future__ import annotations
 
import pathlib
from typing import Callable, List, Optional, Tuple, Union
 
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from monai.transforms import (
    Compose,
    RandAdjustContrastd,
    RandAffined,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
)
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import DataLoader, random_split

def build_transforms(
    modality: List[str],
    spatial_size: Tuple[int, int] = (128, 128),
    augment: bool = False,
    mode: str = "v2",
) -> Callable:
    """Return preprocessing transforms.

    Steps:
      1. HU clipping [-1024, 3071]  → handled in Dataset._load()
      2. Body mask applied           → handled in Dataset.__getitem__()
      3. [0, 1] normalization        → handled in Dataset._load()
      4. Resize H×W → spatial_size (D axis preserved)
      5. (train only) augmentation, see `mode`

    Args:
        modality:     Image key list, e.g. ["cbct", "ct"].
        spatial_size: Resize target (H, W).
        augment:      Add augmentation when True (train only).
        mode:         "v2"（默认，推荐）几何增广 + CBCT 专属强度扰动；
                      "v1"（历史）gamma 对比度增广 + 轻微仿射。

    ⚠️ 为什么默认改成 v2
    -------------------
    v1 的 `RandAdjustContrast(gamma∈[0.5,1.5])` 会作用在 [0,1] 归一化后的图上。
    用 HU 固定窗归一化时体内值只有 ~0.19，gamma 能把它变成 0.09~0.45（2–5 倍），
    且对 cbct / ct **独立采样**，配对关系被破坏 —— 模型永远拟合不了，训得越久越偏。
    实测（SynthRAD2025）：去掉 gamma 后 TH +2.7 dB、AB +2.0 dB、HN +0.6 dB。
    2023 数据用逐体积 min-max（体内≈0.5），gamma 破坏性小得多，所以当时没暴露。
    """
    image_keys = [m for m in modality if m in ("cbct", "ct")]
    all_keys   = image_keys + ["mask"]

    transforms = [ResizeHW(all_keys, spatial_size)]

    if augment and mode == "v1":
        transforms.append(
            RandAdjustContrastd(
                keys=image_keys,
                prob=0.5,
                gamma=(0.5, 1.5),
            )
        )
        transforms.append(
            RandAffined(
                keys=all_keys,
                prob=0.5,
                rotate_range   =[(-0.0873, 0.0873)] * 3,
                translate_range=[(-1, 1)]            * 3,
                scale_range    =[(-0.05,  0.05)]     * 3,
                mode           =["bilinear" if k != "mask" else "nearest"
                                 for k in all_keys],
                padding_mode   ="zeros",
            )
        )
    elif augment:  # v2
        # 1) 几何：水平翻转 + 仿射（不对强度做非线性变换）
        transforms.append(RandFlipd(keys=all_keys, spatial_axis=1, prob=0.5))
        transforms.append(
            RandAffined(
                keys=all_keys,
                prob=0.5,
                rotate_range   =[(-0.1745, 0.1745)] * 3,   # ±10°
                translate_range=[(-8, 8)]          * 3,    # ±8 px
                scale_range    =[(-0.10, 0.10)]    * 3,    # ±10%
                mode           =["bilinear" if k != "mask" else "nearest"
                                 for k in all_keys],
                padding_mode   ="zeros",
            )
        )
        # 2) CBCT 专属的全局偏移/缩放：模拟不同中心/扫描协议的标定差异。
        #    只动 cbct、不动 ct，让模型学会对整体强度漂移免疫（TH/AB 的主要误差来源）。
        if "cbct" in image_keys:
            transforms.append(
                RandShiftIntensityd(keys=["cbct"], offsets=0.05, prob=0.5)
            )
            transforms.append(
                RandScaleIntensityd(keys=["cbct"], factors=0.10, prob=0.5)
            )

    return Compose(transforms)


class ResizeHW:
    """Module-level picklable resize transform (Windows multiprocessing-safe)."""

    def __init__(self, keys: List[str], spatial_size: Tuple[int, int]):
        self.keys = keys
        self.spatial_size = spatial_size

    def __call__(self, data: dict) -> dict:
        for key in self.keys:
            if key not in data:
                continue
            img = data[key]
            if not isinstance(img, torch.Tensor):
                img = torch.as_tensor(img)

            mode  = "nearest" if key == "mask" else "bilinear"
            align = None      if key == "mask" else False

            if img.ndim == 2:
                img = img.unsqueeze(0)

            resized_slices = []
            for d in range(img.shape[0]):
                sl   = img[d].unsqueeze(0).unsqueeze(0).float()  # (1, 1, H, W)
                sl_r = F.interpolate(sl, size=self.spatial_size, mode=mode, align_corners=align)
                resized_slices.append(sl_r.squeeze(0).squeeze(0))

            data[key] = torch.stack(resized_slices, dim=0)
        return data
 
 
class SynthRad2025(Dataset):
    """SynthRad2025 per-subject 3D volume dataset.

    Args:
        root:        Data root path (with anatomy subdirectories) or
                     a list of subject directory paths.
        modality:    List of modalities to load, e.g. ["cbct", "ct"].
        anatomy:     Anatomy types to search when using root path,
                     e.g. ["AB", "HN", "TH"]. None searches all subdirectories.
        transform:   Callable transform (dict → dict).
        hu_min:      CT HU clipping lower bound.
        hu_max:      CT HU clipping upper bound.
        apply_mask:  Zero-fill outside body mask when True.

    Each item:
        {
            "subj_id": str,
            "cbct"  : FloatTensor (D, H, W),   # if included in modality
            "ct"    : FloatTensor (D, H, W),   # if included in modality
            "mask"  : FloatTensor (D, H, W),
        }
    """
 
    def __init__(
        self,
        root: Union[str, pathlib.Path, List[Union[str, pathlib.Path]]],
        modality: List[str],
        anatomy: Optional[List[str]] = None,
        transform: Optional[Callable] = None,
        hu_min: float = -1024.0,
        hu_max: float = 3071.0,
        apply_mask: bool = True,
        n_slices: Optional[int] = None,
    ) -> None:
        self.modality = modality
        self.transform = transform
        self.hu_min = hu_min
        self.hu_max = hu_max
        self.apply_mask = apply_mask
        self.n_slices = n_slices
        if self.n_slices is None:
            _m = pathlib.PurePath(str(root)).name
            if _m.startswith('n') and _m[1:].isdigit():
                self.n_slices = int(_m[1:])
 
        subject_dirs = self._resolve_subject_dirs(root, anatomy)
        self.subject_dirs, skipped = self._validate(subject_dirs)
 
        if skipped:
            print(f"[SynthRad2025] {skipped} subjects skipped (missing files)")
        print(f"[SynthRad2025] valid subjects: {len(self.subject_dirs)} | "
              f"modality: {self.modality}")
  
    def _resolve_subject_dirs(
        self,
        root: Union[str, pathlib.Path, List],
        anatomy: Optional[List[str]],
    ) -> List[pathlib.Path]:
        if isinstance(root, list):
            return [pathlib.Path(d) for d in root]
 
        root = pathlib.Path(root)
        if anatomy:
            dirs = []
            for anat in [a.upper() for a in anatomy]:
                anat_path = root / anat
                if anat_path.exists():
                    dirs.extend(sorted(p for p in anat_path.iterdir() if p.is_dir()))
                else:
                    print(f"[SynthRad2025] warning: {anat_path} not found")
            return dirs
        return sorted(p for p in root.iterdir() if p.is_dir())
 
    def _validate(
        self, dirs: List[pathlib.Path]
    ) -> Tuple[List[pathlib.Path], int]:
        valid, skipped = [], 0
        for d in dirs:
            has_mod  = all(self._find_modality_file(d, m) is not None for m in self.modality)
            has_mask = self._find_modality_file(d, "mask") is not None
            if has_mod and has_mask:
                valid.append(d)
            else:
                skipped += 1
        return valid, skipped

    @staticmethod
    def _find_modality_file(
        subj_dir: pathlib.Path, modality: str
    ) -> Union[pathlib.Path, None]:
        """Find {modality}.mha or {modality}.nii.gz in a subject dir, or None."""
        mha = subj_dir / f"{modality}.mha"
        if mha.exists():
            return mha
        nii = subj_dir / f"{modality}.nii.gz"
        if nii.exists():
            return nii
        return None

    def _load(self, path: Union[str, pathlib.Path], modality: str) -> torch.Tensor:
        """Load mha → float32 Tensor.
        CT:   HU clipping [-1024, 3071] then [0, 1] normalization.
        CBCT: volume-level min-max normalization without clipping.
        """
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float32)
        if modality == "ct":
            arr = np.clip(arr, self.hu_min, self.hu_max)
            arr = (arr - self.hu_min) / (self.hu_max - self.hu_min)
        else:  # cbct
            lo, hi = arr.min(), arr.max()
            if hi > lo:
                arr = (arr - lo) / (hi - lo)
        return torch.from_numpy(arr)
 
    def _load_mask(self, path: Union[str, pathlib.Path]) -> torch.Tensor:
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float32)
        return torch.from_numpy(arr)

    @property
    def n_windows_per_subject(self) -> int:
        return 1

    def __len__(self) -> int:
        return len(self.subject_dirs)
 
    def _extract_window(self, arr: torch.Tensor) -> torch.Tensor:
        """Extract n_slices centered (train: random-offset) window along depth.

        arr: (D, H, W). Returns (n_slices, H, W) if D >= n_slices else (D, H, W).
        """
        n = self.n_slices
        if n is None or arr.shape[0] < n:
            return arr
        D = arr.shape[0]
        max_start = D - n
        if self.transform is not None:
            start = int(torch.randint(0, max_start + 1, (1,)).item())
        else:
            start = max_start // 2
        return arr[start:start + n]

    def __getitem__(self, idx: int) -> dict:
        d = self.subject_dirs[idx]
        mask = self._load_mask(self._find_modality_file(d, "mask"))

        data: dict = {"subj_id": d.name, "mask": mask}
        for m in self.modality:
            img = self._load(self._find_modality_file(d, m), modality=m)
            data[m] = img * mask if self.apply_mask else img
            data[m] = self._extract_window(data[m])

        data["mask"] = self._extract_window(data["mask"])

        if self.transform:
            data = self.transform(data)
        return data

class CachedVolDataset(Dataset):
    """SynthRad volume dataset reading pre-resized .pt caches.

    Cache layout (produced by scripts/prepare_real_cache.py):
        {root}/train/n{n}/{BRAIN,PELVIS}/{subj}.pt
    each .pt is a dict {"cbct","ct","mask": FloatTensor (D, S, S)} of RAW voxel
    values (CT in HU, CBCT raw, mask 0/1). Normalization, mask application and
    n_slices window extraction happen here, exactly matching SynthRad2025.

    Args:
        root:     Cache root (contains train/n{n}/...).
        modality: List of modalities, e.g. ["cbct", "ct"].
        anatomy:  List of uppercase anatomy names, e.g. ["BRAIN", "PELVIS"].
        n_slices: Window depth to extract along D (None → keep full volume).
        transform: dict → dict transform (resize already done; augment only).
        hu_min / hu_max: CT HU clipping range (default SynthRad [-1024, 3071]).
        apply_mask: Zero-fill outside body mask when True.
    """

    def __init__(
        self,
        root: Union[str, pathlib.Path, List[Union[str, pathlib.Path]]],
        modality: List[str],
        anatomy: Optional[List[str]] = None,
        n_slices: Optional[int] = None,
        transform: Optional[Callable] = None,
        hu_min: float = -1024.0,
        hu_max: float = 3071.0,
        apply_mask: bool = True,
        preload: bool = False,
        random_window: Optional[bool] = None,
    ) -> None:
        self.modality = modality
        self.transform = transform
        self.hu_min = hu_min
        self.hu_max = hu_max
        self.apply_mask = apply_mask
        self.preload = preload
        # Which slice window / pre-cached window index to sample.
        #   None  -> legacy behaviour: random when a transform is attached
        #            (training), centre when transform is None (evaluation).
        #   True  -> always sample a random window (training).
        #   False -> always the centre window (validation). Validation must be
        #            deterministic: a random start plus random augmentation makes
        #            val_recon jump between epochs, so a patience-based early
        #            stop misfires while the cosine LR is still at its peak.
        self.random_window = (transform is not None) if random_window is None else bool(random_window)

        if n_slices is None and isinstance(root, (str, pathlib.Path)):
            m = pathlib.PurePath(str(root)).name
            if m.startswith("n") and m[1:].isdigit():
                n_slices = int(m[1:])
        self.n_slices = n_slices

        self.files: List[pathlib.Path] = []
        if isinstance(root, (str, pathlib.Path)):
            base = pathlib.Path(root)
            if anatomy:
                for anat in [a.upper() for a in anatomy]:
                    d = base / anat
                    if d.exists():
                        self.files.extend(sorted(d.glob("*.pt")))
                    else:
                        print(f"[CachedVolDataset] warning: {d} not found")
            else:
                self.files = sorted(base.glob("*.pt"))
        else:
            for r in root:
                self.files.extend(pathlib.Path(r).glob("*.pt"))
        self.files = sorted(set(self.files))
        print(f"[CachedVolDataset] {len(self.files)} cached subjects | "
              f"modality: {self.modality} | n_slices: {self.n_slices}")

        # Preload all small cache volumes into RAM (fixes per-file mmap/handle
        # accumulation that makes a long training progressively slower).
        self._cache: dict = {}
        if self.preload:
            import time as _t
            t0 = _t.time()
            for f in self.files:
                # keep raw tensors; don't re-normalize here (done in __getitem__)
                self._cache[f] = torch.load(str(f), map_location="cpu",
                                            weights_only=False, mmap=False)
            print(f"[CachedVolDataset] preloaded {len(self._cache)} subjects into RAM "
                  f"in {_t.time()-t0:.1f}s")

    def __len__(self) -> int:
        return len(self.files)

    @property
    def subject_dirs(self) -> List[pathlib.Path]:
        """Compatibility alias — subject file paths (for anatomy lookups)."""
        return self.files

    @property
    def subj_anatomy(self) -> dict:
        return {f.stem: f.parent.name for f in self.files}

    @staticmethod
    def _window(arr: torch.Tensor, n: Optional[int], random: bool) -> torch.Tensor:
        """Extract n_slices centered (or random-offset) window along depth."""
        if n is None or arr.shape[0] < n:
            return arr
        D = arr.shape[0]
        max_start = D - n
        if random:
            start = int(torch.randint(0, max_start + 1, (1,)).item())
        else:
            start = max_start // 2
        return arr[start:start + n]

    def __getitem__(self, idx: int) -> dict:
        d = self.files[idx]
        raw = self._cache.get(d) if self.preload else None
        if raw is None:
            # mmap=False: avoid Windows mmap handle leak that accumulates per file
            raw = torch.load(str(d), map_location="cpu", weights_only=False, mmap=False)

        # New multi-window cache: each raw tensor is (K, n5, H, W) — pick one
        # window at random so training sees windows spread across the depth.
        if raw["mask"].ndim == 4:
            K = raw["mask"].shape[0]
            wi = int(torch.randint(0, K, (1,)).item()) if self.random_window else (K // 2)
            raw = {k: v[wi] for k, v in raw.items()}   # -> (n5, H, W)

        mask = raw["mask"]
        n = self.n_slices
        if n is None or mask.shape[0] < n:
            n = mask.shape[0]

        # CRITICAL: draw ONE window offset and reuse it for mask/ct/cbct.
        # _window(..., random=True) samples its own random start on every call,
        # so calling it per-modality samples different anatomical depths for the
        # CBCT input and the CT target — the model then learns to map unrelated
        # slices onto each other and degenerates into condition-independent
        # noise. Pick the start once and slice everything with it.
        D_total = mask.shape[0]
        if n is None or D_total <= n or not self.random_window:
            start = max(0, (D_total - n) // 2) if n is not None else 0
        else:
            start = int(torch.randint(0, D_total - n + 1, (1,)).item())
        stop = start + n

        mask = mask[start:stop]

        data: dict = {"subj_id": d.stem, "mask": mask}
        for m in self.modality:
            arr = raw[m]
            if m == "ct":
                arr = torch.clamp(arr, self.hu_min, self.hu_max)
                arr = (arr - self.hu_min) / (self.hu_max - self.hu_min)
            else:  # cbct volume-level min-max
                lo, hi = arr.min(), arr.max()
                if hi > lo:
                    arr = (arr - lo) / (hi - lo)
            img = arr[start:stop]                      # SAME window as the mask
            data[m] = img * mask if self.apply_mask else img

        if self.transform:
            data = self.transform(data)
        return data
