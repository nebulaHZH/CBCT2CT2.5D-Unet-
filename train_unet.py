#!/usr/bin/env python3

"""train_unet.py ? U-NetBCTT?")
?results/COMPARISON_128_vs_256.md



1. **?*

   train / val / test ?88 / 36 / 36 scripts/make_split.py?   val ?best.ptest  best ?

2. **?*

   ?   ?scripts/volume_infer.py?

3. ****

   `--spatial_size` ?`--cache_dir` 128 / 256 
   atch 4?5000 r 2e-4ase_ch 48um_res_units 2?

?28 

    python -u train_unet.py \

      --cache_dir ../CBCT2CT_2.5D/data/real_cache128vol --spatial_size 128 \

      --split_file splits/seed42_288_36_36.json \

      --num_steps 15000 --batch_size 4 --num_workers 4 \

      --base_ch 48 --num_res_units 2 \

      --checkpoint_dir checkpoints --exp_name unet128_fixed

"""
from __future__ import annotations



import argparse

import copy

import json

import pathlib

import time



import torch

import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset

from tqdm.auto import tqdm



from monai.networks.nets import UNet

from monai.utils import set_determinism



from data.synthrad2025 import CachedVolDataset, build_transforms

from data.mmap_dataset import MmapVolDataset

from models.compositional import CompositionalUNet, composition_ce, pseudo_class

from models.enc_unet import build_net
from models.seg_student import SegStudent, afp_loss

from models.perceptual import VGGPerceptual, ssim_loss

from models.gan import PatchDiscriminator, d_loss, g_adv_loss

from scripts.volume_infer import (

    HU_MAX,

    HU_MIN,

    HU_RANGE,

    aggregate,

    evaluate_subjects,

)





class ModelEMA:

    """?")
    ?0.2?.5 dB?    """


    def __init__(self, model: torch.nn.Module, decay: float):

        self.decay = decay

        self.ema = copy.deepcopy(model).eval()

        for p in self.ema.parameters():

            p.requires_grad_(False)



    @torch.no_grad()

    def update(self, model: torch.nn.Module) -> None:

        d = self.decay

        for p_ema, p in zip(self.ema.parameters(), model.parameters()):

            p_ema.mul_(d).add_(p.detach(), alpha=1.0 - d)

        for b_ema, b in zip(self.ema.buffers(), model.buffers()):

            b_ema.copy_(b)





def get_args():

    p = argparse.ArgumentParser()

    p.add_argument("--cache_dir", type=str, required=True)

    p.add_argument("--anatomy", nargs="+", default=["BRAIN", "PELVIS"])

    p.add_argument("--in_channels", type=int, default=5)

    p.add_argument("--spatial_size", type=int, default=128)

    p.add_argument("--batch_size", type=int, default=4)

    p.add_argument("--num_workers", type=int, default=4)

    p.add_argument("--preload", action="store_true")

    p.add_argument("--split_file", type=str, default="splits/seed42_288_36_36.json",

                   help="split json produced by scripts/make_split.py")

    p.add_argument("--val_ratio", type=float, default=None,

                   help="[deprecated] ignored; split is controlled by --split_file")

    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--num_steps", type=int, default=15000)

    p.add_argument("--lr", type=float, default=2e-4)

    p.add_argument("--weight_decay", type=float, default=1e-4)

    p.add_argument("--warmup_steps", type=int, default=500)

    p.add_argument("--eval_every", type=int, default=1500)

    p.add_argument("--eval_batch_size", type=int, default=8)

    p.add_argument("--log_every", type=int, default=500)

    p.add_argument("--soft_tissue_weight", type=float, default=2.0)

    p.add_argument("--base_ch", type=int, default=48)

    p.add_argument("--num_res_units", type=int, default=2)

    p.add_argument("--ema_decay", type=float, default=0.0,

                   help=">0  EMA 0.999?EMA ")

    p.add_argument("--no_augment", action="store_true",

                   help="?")
    p.add_argument("--augment_mode", type=str, default="v2", choices=["v1", "v2"],

                   help="v2=  + CBCT 1 =  gamma  HU ?")
    p.add_argument("--hf_weight", type=float, default=0.0,

                   help=">0 ?Laplacian  L1 ?MS-SSIM/ 0.2~1.0")

    p.add_argument("--ms_weight", type=float, default=0.0,

                   help=">0  L1 1/2?/4 0.2~1.0")

    p.add_argument("--hist_weight", type=float, default=0.0,

                   help=">0 ?GT ?HU ?"
                        "?0.05~0.2")

    p.add_argument("--anchor_weight", type=float, default=0.0,

                   help="--model comp ?"
                        "?_bone  650  ~410 HU?HU "

                        " 1e-4~5e-4?HU ")

    p.add_argument("--model", type=str, default="unet", choices=["unet", "comp"],

                   help="unet= HUomp=?+  + ?")
    p.add_argument("--backbone", type=str, default="unet", choices=["unet", "mednext"],

                   help="--model comp net=ResUNetednext=ConvNeXt  MedNeXt")

    p.add_argument("--encoder", type=str, default="none",

                   choices=["none", "resnet18", "resnet34", "resnet50",

                            "hrnet_w18", "hrnet_w32", "hrnet_w48",

                            "unetpp", "unetpp:resnet34", "unetpp:resnet50"],

                   help="none= MONAI UNet?ImageNet  "

                        "+ U-Net models/enc_unet.py?")
    p.add_argument("--encoder_lr", type=float, default=1e-4,

                   help="--encoder ?none ")

    p.add_argument("--pretrained", action="store_true",

                   help=" ImageNet ?2026-11-13 "

                        "?")
    p.add_argument("--edge_head", action="store_true",

                   help="HRNet ?logits?"
                        "?6.8%  1 ?")
    p.add_argument("--edge_weight", type=float, default=0.0,

                   help=">0 ?BCE ?--edge_head 0.3~1.0")

    p.add_argument("--deep_sup", action="store_true",

                   help="U-Net++  X[0][j] ?"
                        "?0.5^j ?")
    p.add_argument("--deep_sup_weight", type=float, default=0.5,

                   help=" 0.5?")
    p.add_argument("--ce_weight", type=float, default=0.1,

                   help="--model comp ?")
    p.add_argument("--dino_weight", type=float, default=0.0,

                   help=">0 ?DINOv3  0.02~0.08?")
    p.add_argument("--dino_model", type=str, default="vit_small_patch16_dinov3")

    p.add_argument("--dino_layers", type=str, default="2,5,8,11",

                   help="?ViT block ?-based?")
    p.add_argument("--dino_size", type=int, default=224)

    p.add_argument("--dino_window", type=float, nargs=2, default=[-1024.0, 1000.0],

                   help=" RGB ?HU ?")
    p.add_argument("--bias_weight", type=float, default=0.0,

                   help=">0  HU ?0.3~1.0")

    p.add_argument("--dino_batch", type=int, default=0,

                   help=" DINO?=? ?")

    p.add_argument("--edge_mag_weight", type=float, default=0.0,

                   help=" L1 EAGLE-lite 0.02~0.1")

    p.add_argument("--afp_weight", type=float, default=0.0,
                   help="AFP anatomical-feature loss weight (needs --afp_ckpt)")

    p.add_argument("--afp_ckpt", type=str, default="checkpoints/seg_student/best.pt",
                   help="frozen student segmentation net for AFP")
    p.add_argument("--afp_scale_weights", type=str, default="1.0,0.67,0.34",
                   help="per-scale AFP weights (deep->shallow); calibrated so deep features dominate")

    p.add_argument("--perc_weight", type=float, default=0.0,

                   help=">0 ?VGG-19  0.01~0.05?")
    p.add_argument("--ssim_weight", type=float, default=0.0,

                   help=">0 ?SSIM ?0.05~0.2?")
    p.add_argument("--adv_weight", type=float, default=0.0,

                   help=">0 ?PatchGAN ?0.02~0.1?")
    p.add_argument("--d_lr", type=float, default=1e-4, help="")

    p.add_argument("--init_ckpt", type=str, default="",

                   help="?checkpoint ?")
    p.add_argument("--device", type=int, default=0)

    p.add_argument("--checkpoint_dir", type=str, default="checkpoints")

    p.add_argument("--exp_name", type=str, default="unet128_fixed")

    p.add_argument("--test_at_end", action="store_true", default=True)

    p.add_argument("--no_test_at_end", dest="test_at_end", action="store_false")

    return p.parse_args()





def load_split(path: str) -> dict:

    p = pathlib.Path(path)

    if not p.is_file():

        raise FileNotFoundError(

            f"?{p}n"

            f"  python scripts/make_split.py --cache_dir <cache> --out {p}"

        )

    return json.loads(p.read_text(encoding="utf-8"))





def build_datasets(a: argparse.Namespace, split: dict):

    ss = (a.spatial_size, a.spatial_size)

    root = f"{a.cache_dir}/train/n{a.in_channels}"

    # .npy memmap: avoids loading 160 MB per case
    use_mmap = any((pathlib.Path(root) / an).glob("*.npy") for an in a.anatomy)

    cls = MmapVolDataset if use_mmap else CachedVolDataset

    ds = cls(

        root=root, modality=["cbct", "ct"], anatomy=a.anatomy,

        n_slices=a.in_channels,

        transform=build_transforms(["cbct", "ct"], spatial_size=ss,

                                   augment=not a.no_augment, mode=a.augment_mode),

        preload=a.preload if not use_mmap else False,

        random_window=True,

    )

    if use_mmap:

        print("[data] using memmap cache (.npy)")

    stem_to_idx = {f.stem: i for i, f in enumerate(ds.files)}

    missing = [s for s in split["train"] + split["val"] + split["test"] if s not in stem_to_idx]

    if missing:

        raise RuntimeError(f"{len(missing)} ?split ?{missing[:5]}")



    tr_idx = [stem_to_idx[s] for s in split["train"]]

    va_files = [ds.files[stem_to_idx[s]] for s in split["val"]]

    te_files = [ds.files[stem_to_idx[s]] for s in split["test"]]

    print(f"train: {len(tr_idx)}, val: {len(va_files)}, test: {len(te_files)}")

    return ds, tr_idx, va_files, te_files





_HIST_Q = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)





def hist_loss(pred, gt, mask, quantiles=_HIST_Q):

    """ GT ?HU ?")
    L1 ??

    ?MAE ?37%  L1 ?    ""

    ?    """
    m = mask > 0

    p = pred[m]

    g = gt[m]

    if p.numel() < 2000:

        return pred.new_zeros(())

    q = torch.tensor(quantiles, device=pred.device, dtype=pred.dtype)

    return (torch.quantile(p, q) - torch.quantile(g, q)).abs().mean()





_ANCHOR01 = None





def anchor_regularizer(mu, ref_hu=(-1000.0, -90.0, 40.0, 650.0)):

    """?HU?")
    _bone  650  ~410 HU? +

    "?L1?    ?~330 HU?    """

    ref = torch.tensor([(h - HU_MIN) / HU_RANGE for h in ref_hu],

                       device=mu.device, dtype=mu.dtype)

    return ((mu - ref).abs().mean()) * HU_RANGE





def edge_target(gt01, mask, percentile=90.0):

    """?GT ?")
    ?026-11-14

    1) | > 60 HU 60.1% ???       ?87.8% ?    2)  92 ?33 ?8% ?~50%?    ?90 ?*** 10%?    ?6.8%  1 ?    """
    gt_hu = gt01 * HU_RANGE + HU_MIN

    gx = torch.zeros_like(gt_hu)

    gy = torch.zeros_like(gt_hu)

    gx[:, :, :, 1:] = (gt_hu[:, :, :, 1:] - gt_hu[:, :, :, :-1]).abs()

    gy[:, :, 1:, :] = (gt_hu[:, :, 1:, :] - gt_hu[:, :, :-1, :]).abs()

    mag = gx + gy

    m = mask[:, :1]



    flat = mag[m.expand_as(mag) > 0]

    if flat.numel() < 100:

        return torch.zeros_like(mag)

    thr = torch.quantile(flat.float(), percentile / 100.0)

    return (mag > thr).float() * m





def weighted_l1(pred, gt, mask, soft_w):

    """ L1?"""
    w = mask

    if soft_w != 1.0:

        gt_hu = gt * HU_RANGE + HU_MIN

        w = mask * (1.0 + (soft_w - 1.0) * (gt_hu.abs() < 100).float())

    return ((pred - gt).abs() * w).sum() / w.sum().clamp(min=1.0)





_LAPLACIAN = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)





def laplacian(x: torch.Tensor) -> torch.Tensor:

    """33 ?"""
    k = _LAPLACIAN.to(x.device, x.dtype)

    return torch.nn.functional.conv2d(torch.nn.functional.pad(x, (1, 1, 1, 1), mode="replicate"), k)





def hf_loss(pred, gt, mask, soft_w):

    """aplacian?L1?")
    L1 ??SNR ?    ?MS-SSIM / ?    """
    w = mask

    if soft_w != 1.0:

        gt_hu = gt * HU_RANGE + HU_MIN

        w = mask * (1.0 + (soft_w - 1.0) * (gt_hu.abs() < 100).float())

    lp = laplacian(pred * mask)

    lg = laplacian(gt * mask)

    return ((lp - lg).abs() * w).sum() / w.sum().clamp(min=1.0)





def ms_loss(pred, gt, mask, scales=(2, 4)):

    """?L1 1/2?/4 ?L1?")
     MS-SSIM 

    ?    """
    total = pred.new_zeros(())

    for s in scales:

        p = torch.nn.functional.avg_pool2d(pred, s)

        g = torch.nn.functional.avg_pool2d(gt, s)

        m = torch.nn.functional.avg_pool2d(mask, s)

        total = total + (((p - g).abs() * m).sum() / m.sum().clamp(min=1.0))

    return total / max(1, len(scales))





def tissue_bias_loss(pred, gt, mask, min_vox: int = 2000):

    """HU ??

    esults/ERROR_DIAGNOSIS.md?+188 HU ?88 HU?     L1  GT ?air/fat/soft/bone?    "??GT ??HU  / 4095?    """

    hu_p = pred[:, 0] * HU_RANGE + HU_MIN

    hu_g = gt[:, 0] * HU_RANGE + HU_MIN

    cls = pseudo_class(gt)                      # (B,H,W)

    b = mask[:, 0] > 0

    total = pred.new_zeros(())

    n = 0

    for k in range(4):

        sel = (cls == k) & b

        if int(sel.sum()) < min_vox:

            continue

        total = total + (hu_p[sel].mean() - hu_g[sel].mean()).abs()

        n += 1

    return total / max(n, 1) / HU_RANGE





def edge_mag_loss(pred, gt, mask):

    """?L1AGLE-lite?")
     46.8%  1 ?GT ?43%?     BCE p=0.84

    ?|red| ?|t|  ??    """
    def g(x):

        gx = torch.nn.functional.pad((x[:, :, :, 1:] - x[:, :, :, :-1]).abs(), (0, 1, 0, 0))

        gy = torch.nn.functional.pad((x[:, :, 1:, :] - x[:, :, :-1, :]).abs(), (0, 0, 0, 1))

        return gx + gy



    m = (mask[:, 0:1] > 0).to(pred.dtype)

    return ((g(pred[:, 0:1]) - g(gt[:, 0:1])).abs() * m).sum() / m.sum().clamp(min=1.0)





def make_model(a: argparse.Namespace):

    """?models/enc_unet.build_net ?eval_unet.py ?"""
    return build_net(vars(a), in_channels=a.in_channels)





def main() -> None:

    a = get_args()

    if a.val_ratio is not None:

        print(f"[warn] --val_ratio={a.val_ratio} "

              f"?--split_file={a.split_file} rain/val/test ?, flush=True")
    device = torch.device(f"cuda:{a.device}" if torch.cuda.is_available() else "cpu")

    set_determinism(seed=a.seed)

    print(f"GPU: {torch.cuda.get_device_name(a.device) if torch.cuda.is_available() else 'cpu'}")



    split = load_split(a.split_file)

    ds, tr_idx, va_files, te_files = build_datasets(a, split)



    tl = DataLoader(Subset(ds, tr_idx), batch_size=a.batch_size, shuffle=True,

                    num_workers=a.num_workers, drop_last=True, pin_memory=True)



    model = make_model(a).to(device)

    student = None
    if a.afp_weight > 0:
        from models.seg_student import SegStudent, afp_loss
        sck = torch.load(a.afp_ckpt, map_location=device, weights_only=False)
        student = SegStudent(in_channels=1, n_classes=int(sck.get("n_classes", 8))).to(device)
        student.load_state_dict(sck["model_state_dict"])
        student.eval()
        for prm in student.parameters():
            prm.requires_grad_(False)
        print("[afp] student loaded from", a.afp_ckpt, "n_classes=", sck.get("n_classes", 8))

    print(f"[unet] params: {sum(p.numel() for p in model.parameters()):,}  "

          f"spatial={a.spatial_size}  cache={a.cache_dir}")

    if a.init_ckpt:

        ck = torch.load(a.init_ckpt, map_location=device, weights_only=False)

        model.load_state_dict(ck["model_state_dict"])

        print(f"[init] loaded {a.init_ckpt} (step={ck.get('step')}, "

              f"val_psnr={ck.get('psnr_body')})", flush=True)

    dino = None

    if a.dino_weight > 0:

        from models.dino_perceptual import DinoV3Perceptual

        dino = DinoV3Perceptual(

            model_name=a.dino_model,

            layers=tuple(int(x) for x in a.dino_layers.split(",")),

            size=a.dino_size, win=tuple(a.dino_window),

        ).to(device)

        print(f"[dino] {a.dino_model} layers={dino.layers} size={dino.size} "

              f"win={dino.win} weight={a.dino_weight}", flush=True)

    vgg = None

    if a.perc_weight > 0:

        vgg = VGGPerceptual().to(device)

        print(f"[perc] VGG-19 perceptual weight={a.perc_weight} "

              f"ssim_weight={a.ssim_weight}", flush=True)

    disc = None

    opt_d = None

    if a.adv_weight > 0:

        disc = PatchDiscriminator(1, 64).to(device)

        opt_d = torch.optim.Adam(disc.parameters(), lr=a.d_lr, betas=(0.5, 0.999))

        print(f"[gan] PatchGAN adv_weight={a.adv_weight} d_lr={a.d_lr}", flush=True)

    ema = ModelEMA(model, a.ema_decay) if a.ema_decay > 0 else None

    net_eval = ema.ema if ema is not None else model

    if ema is not None:

        print(f"[unet] EMA enabled, decay={a.ema_decay}")

    if getattr(a, "encoder", "none") != "none":

        enc_ids = {id(p) for n, p in model.named_parameters() if "encoder." in n}

        groups = [{"params": [p for p in model.parameters() if id(p) in enc_ids],

                   "lr": a.encoder_lr},

                  {"params": [p for p in model.parameters() if id(p) not in enc_ids],

                   "lr": a.lr}]

        opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)

        print(f"[enc] {a.encoder}  encoder_lr={a.encoder_lr}  decoder_lr={a.lr}  "

              f"encoder_params={sum(p.numel() for p in model.parameters() if id(p) in enc_ids):,}",

              flush=True)

    else:

        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(

        (s + 1) / max(1, a.warmup_steps),

        0.5 * (1 + torch.cos(torch.tensor(3.141592653589793 *

              min(1.0, max(0.0, (s - a.warmup_steps) / max(1, a.num_steps - a.warmup_steps)))))) ))

    scaler = torch.amp.GradScaler("cuda", enabled=True)



    out = pathlib.Path(a.checkpoint_dir) / a.exp_name

    out.mkdir(parents=True, exist_ok=True)

    (out / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")



    best = float("-inf")

    best_step = -1

    history: list[dict] = []

    mid = a.in_channels // 2

    it = iter(tl)

    t_start = time.time()

    pbar = tqdm(range(a.num_steps), desc=f"U-Net {a.spatial_size}")

    for step in pbar:

        try:

            b = next(it)

        except StopIteration:

            it = iter(tl); b = next(it)

        x = b["cbct"].to(device)

        g = b["ct"][:, mid:mid + 1].to(device)

        m = b["mask"][:, mid:mid + 1].to(device)

        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):

            # model forward parts
            if a.model == "comp":

                pred, logits, _ = model(x, return_parts=True)

            else:

                pred, logits = model(x), None

            #  clamp ?[0,1]?clamp?            # ?HU ?3071+ 

            pred = torch.clamp(pred.float(), 0.0, 1.0)

            loss = weighted_l1(pred, g, m, a.soft_tissue_weight)

            if a.hf_weight > 0:

                loss = loss + a.hf_weight * hf_loss(pred, g, m, a.soft_tissue_weight)

            if a.ms_weight > 0:

                loss = loss + a.ms_weight * ms_loss(pred, g, m)

            if a.hist_weight > 0:

                loss = loss + a.hist_weight * hist_loss(pred, g, m)

            loss_dino = None

            if dino is not None:

                with torch.autocast("cuda", enabled=False):

                    if 0 < a.dino_batch < pred.shape[0]:

                        idx = torch.randperm(pred.shape[0], device=pred.device)[:a.dino_batch]

                        loss_dino = dino(pred[idx], g[idx], m[idx])

                    else:

                        loss_dino = dino(pred, g, m)

                loss = loss + a.dino_weight * loss_dino

            if a.perc_weight > 0 and vgg is not None:

                with torch.autocast("cuda", enabled=False):

                    loss = loss + a.perc_weight * vgg(pred, g)

                    loss = loss + a.ssim_weight * ssim_loss(pred, g, m)

            if a.bias_weight > 0:

                loss = loss + a.bias_weight * tissue_bias_loss(pred, g, m)

            if a.edge_mag_weight > 0:

                loss = loss + a.edge_mag_weight * edge_mag_loss(pred, g, m)

            if a.anchor_weight > 0 and hasattr(model, "mu"):

                loss = loss + a.anchor_weight * anchor_regularizer(model.mu)

            if (a.deep_sup_weight > 0

                    and getattr(model, "last_aux", None)):

                aux = 0.0

                for j, s in enumerate(model.last_aux):

                    aux = aux + (0.5 ** j) * weighted_l1(

                        torch.clamp(s.float(), 0.0, 1.0), g, m, a.soft_tissue_weight)

                loss = loss + a.deep_sup_weight * aux

            if a.edge_weight > 0 and getattr(model, "last_edge", None) is not None:

                et = edge_target(g, m)

                le = F.binary_cross_entropy_with_logits(model.last_edge, et, reduction="none")

                wm = m[:, :1]

                le = (le * wm).sum() / wm.sum().clamp(min=1.0)

                loss = loss + a.edge_weight * le

            if disc is not None:

                with torch.autocast("cuda", enabled=False):

                    ld = d_loss(disc(g), disc(pred.detach()))

                opt_d.zero_grad(set_to_none=True)

                ld.backward()

                opt_d.step()

                with torch.autocast("cuda", enabled=False):

                    loss = loss + a.adv_weight * g_adv_loss(disc(pred))

            if a.model == "comp" and a.ce_weight > 0:

                loss = loss + a.ce_weight * composition_ce(logits.float(), g, m)

            if a.afp_weight > 0 and student is not None:
                # AFP：在冻结学生分割网络的特征空间对齐预测与 GT（注入解剖先验）
                with torch.no_grad():
                    _, gt_feats = student(g.float(), return_features=True)
                _, pr_feats = student(pred.float(), return_features=True)
                loss = loss + a.afp_weight * (afp_loss(pr_feats, gt_feats, weights=tuple(float(x) for x in a.afp_scale_weights.split(","))))

        opt.zero_grad(set_to_none=True)

        scaler.scale(loss).backward()

        scaler.unscale_(opt)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        scaler.step(opt); scaler.update(); sched.step()

        if ema is not None:

            ema.update(model)

        if step % a.log_every == 0:

            post = {"loss": f"{loss.item():.4f}", "lr": f"{sched.get_last_lr()[0]:.1e}"}

            if loss_dino is not None:

                post["dino"] = f"{float(loss_dino.detach()):.3f}"

            pbar.set_postfix(**post)



        if (step + 1) % a.eval_every == 0 or step + 1 == a.num_steps:

            t_eval = time.time()

            try:

                rows = evaluate_subjects(net_eval, va_files, a.in_channels, device,

                                         batch_size=a.eval_batch_size)

                agg = aggregate(rows)

            except Exception as e:                      # noqa: BLE001

                print(f"[Eval {step+1}] skipped: {type(e).__name__}: {e}", flush=True)

                continue

            dt = time.time() - t_eval

            psnr = agg["ALL"]["psnr_body"]

            mae = agg["ALL"]["mae_body_hu"]

            parts = " / ".join(f"{k} {v['psnr_body']:.2f}"

                               for k, v in agg.items() if k != "ALL")

            tag = ""

            if psnr > best:

                best, best_step = psnr, step + 1

                torch.save({"model_state_dict": net_eval.state_dict(), "step": step + 1,

                            "psnr_body": psnr, "mae_body_hu": mae, "args": vars(a),

                            "ema_decay": a.ema_decay}, out / "best.pt")

                tag = "  [best]"

            history.append({"step": step + 1, "val_psnr_body": psnr, "val_mae_body_hu": mae,

                            "per_anatomy": {k: v["psnr_body"] for k, v in agg.items()

                                            if k != "ALL"},

                            "eval_seconds": dt})

            (out / "val_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

            print(f"[Eval {step+1}] val body PSNR={psnr:.2f} ({parts})  "

                  f"MAE={mae:.1f} HU  ({dt:.0f}s){tag}", flush=True)

            torch.save({"model_state_dict": net_eval.state_dict(), "step": step + 1,

                        "psnr_body": psnr, "mae_body_hu": mae, "args": vars(a),

                        "ema_decay": a.ema_decay}, out / "latest.pt")



    elapsed = time.time() - t_start

    print(f"\n[done] {a.num_steps} steps in {elapsed/3600:.2f} h  "

          f"({elapsed/max(1,a.num_steps):.2f} s/step)  best step={best_step} valPSNR={best:.2f}")



    # ----  best ?test ----

    if a.test_at_end and te_files:

        ck = torch.load(out / "best.pt", map_location=device, weights_only=False)

        model.load_state_dict(ck["model_state_dict"])

        model.eval()

        rows = evaluate_subjects(model, te_files, a.in_channels, device,

                                 batch_size=a.eval_batch_size, verbose=True)

        agg = aggregate(rows)

        (out / "test_metrics.json").write_text(

            json.dumps({"rows": rows, "aggregate": agg, "best_step": best_step}, indent=2),

            encoding="utf-8")

        print(f"\n[TEST] best step {best_step}")

        for anat in list(agg.keys()):

            d = agg[anat]

            print(f"  {anat:7s} n={int(d['n']):3d}  bodyPSNR={d['psnr_body']:.2f}  "

                  f"bodyMAE={d['mae_body_hu']:.1f} HU", flush=True)





if __name__ == "__main__":

    main()



