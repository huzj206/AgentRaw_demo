#!/usr/bin/env python
import os
import argparse
from pathlib import Path
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader

from tqdm import tqdm

from datasets.xyz2rawrgb_full_dataset import XYZ2RawRGBFullDataset
from models.xyz2rawrgb_arch import NETWORK_REGISTRY

from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from PIL import Image, ImageDraw, ImageFont
from imageio import imwrite


def to_8bit(arr):
    arr = np.clip(arr, 0.0, 1.0)
    return (arr * 255.0 + 0.5).astype(np.uint8)


def diff_to_color(diff, scale_mul=5.0):
    """
    使用「平均误差」作为参考的蓝→红映射。

    diff: (H, W, 3), float >= 0
    """
    assert diff.ndim == 3 and diff.shape[2] == 3, "diff 应该是 (H, W, 3)"

    err = np.sqrt(np.sum(diff ** 2, axis=2))  # (H, W)
    mean_err = err.mean()
    if mean_err < 1e-8:
        err_norm = np.zeros_like(err)
    else:
        scale = mean_err * scale_mul
        err_norm = np.clip(err / scale, 0.0, 1.0)

    R = err_norm
    G = np.zeros_like(err_norm)
    B = 1.0 - err_norm

    color = np.stack([R, G, B], axis=-1)
    return np.clip(color, 0.0, 1.0).astype(np.float32)


def make_triptych(gt, pred, psnr, ssim, title_stem=None):
    """
    gt, pred: (H, W, 3), float32, [0,1]
    输出: 拼接后的三连图 (H, 3W, 3) uint8
    """
    H, W, _ = gt.shape

    diff = np.abs(gt - pred)
    diff_color = diff_to_color(diff)

    gt_png = to_8bit(gt)
    pred_png = to_8bit(pred)
    diff_png = to_8bit(diff_color)

    trip = np.concatenate([gt_png, pred_png, diff_png], axis=1)

    img = Image.fromarray(trip)
    draw = ImageDraw.Draw(img)

    # 大号字体
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=80)
    except Exception:
        try:
            font = ImageFont.truetype("arial.ttf", size=80)
        except Exception:
            font = ImageFont.load_default()

    line_spacing = 96  # 行距

    # 左 GT / 中 Pred 标题
    draw.text((20, 20), "GT", fill=(255, 255, 255), font=font)
    draw.text((W + 20, 20), "Pred", fill=(255, 255, 255), font=font)

    # 右侧 Diff 信息
    lines = [
        "Diff",
        f"PSNR: {psnr:.2f} dB",
        f"SSIM: {ssim:.3f}",
        "(Blue = good, Red = bad)",
    ]
    x0 = 2 * W + 20
    y0 = 20
    for line in lines:
        draw.text((x0, y0), line, fill=(255, 255, 255), font=font)
        y0 += line_spacing

    # 底部文件名
    if title_stem:
        draw.text((20, H - line_spacing), title_stem, fill=(255, 255, 255), font=font)

    return np.array(img)


def main():
    parser = argparse.ArgumentParser(description="GT | Pred | Diff 可视化，蓝=误差小 红=误差大")
    parser.add_argument("--xyz_dir", type=str, required=True,
                        help="CIE-XYZ npy 路径（和训练用的一致）")
    parser.add_argument("--rawrgb_dir", type=str, required=True,
                        help="GT RAW-RGB npy 路径（*_full.npy）")
    parser.add_argument("--ckpt", type=str, required=True,
                        help="训练好的 best.pth 路径")
    parser.add_argument("--out_dir", type=str, default="./vis_trip_color_fixed",
                        help="三连图输出目录")
    parser.add_argument("--device", type=str, default="cuda")
    # base_channels / arch 默认从 ckpt 里读，这里只是占位可覆盖
    parser.add_argument("--base_channels", type=int, default=-1,
                        help="网络宽度，默认从 ckpt['args'] 里自动读取")
    parser.add_argument("--arch", type=str, default=None,
                        help="网络结构名：simple / unet_lite，默认从 ckpt['args'] 中自动读取")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--csv_path", type=str, default=None,
                        help="保存 PSNR/SSIM 统计的 CSV 路径（默认 out_dir/metrics.csv）")
    # 强制指定是否按“带 aux_meta”来构建（一般用不到，默认跟 ckpt 一致）
    parser.add_argument("--force_use_aux_meta", type=int, default=-1,
                        help="-1: 跟 ckpt 一致; 0: 强制不用 aux_meta; 1: 强制用 aux_meta")
    # NEW: meta json，用于 test 也走 meta 流程，保证和 train/val 一致
    parser.add_argument("--meta_json_path", type=str, default=None,
                        help="metadata JSON 路径（例如 Nikon_D700.json）。"
                             "如不指定则尝试从 ckpt['args']['meta_json_path'] 里恢复。")

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.csv_path is None:
        csv_path = Path(args.out_dir) / "metrics.csv"
    else:
        csv_path = Path(args.csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # -----------------------------
    #  加载 checkpoint
    # -----------------------------
    try:
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(args.ckpt, map_location=device)

    train_args = ckpt.get("args", {})

    # arch：优先命令行，如果没给就从 ckpt 里读
    if args.arch is not None:
        arch = args.arch
    else:
        arch = train_args.get("arch", "simple")

    if arch not in NETWORK_REGISTRY:
        raise ValueError(f"Unknown arch '{arch}'. "
                         f"Available: {list(NETWORK_REGISTRY.keys())}")

    # base_channels：同样优先命令行，否则自动从 ckpt['args'] 读取
    if args.base_channels > 0:
        base_channels = args.base_channels
    else:
        base_channels = train_args.get("base_channels", 32)

    # 是否使用 aux_meta：默认跟训练时一致，可以用 force_use_aux_meta 覆盖
    if arch == "unet_lite":
        ckpt_use_aux_meta = bool(train_args.get("use_aux_meta", False))
        if args.force_use_aux_meta == -1:
            use_aux_meta = ckpt_use_aux_meta
        else:
            use_aux_meta = bool(args.force_use_aux_meta)

        num_light = int(train_args.get("num_light", 3))
        num_location = int(train_args.get("num_location", 2))
    else:
        use_aux_meta = False
        num_light = None
        num_location = None

    # meta_json_path：优先命令行，否则尝试从 ckpt['args'] 里恢复
    if use_aux_meta:
        meta_json_path = args.meta_json_path or train_args.get("meta_json_path", None)
        if meta_json_path is None:
            raise ValueError(
                "模型在训练时 use_aux_meta=True，但 "
                "vis 阶段既没有通过 --meta_json_path 指定，ckpt['args'] 中也没有 meta_json_path。"
            )
    else:
        meta_json_path = None

    print(f"Loaded checkpoint from: {args.ckpt}")
    print(f"Using arch        = '{arch}'")
    print(f"base_channels     = {base_channels}")
    print(f"use_aux_meta      = {use_aux_meta}")
    if arch == "unet_lite" and use_aux_meta:
        print(f"num_light         = {num_light}")
        print(f"num_location      = {num_location}")
        print(f"meta_json_path    = {meta_json_path}")
    print("Saving triptych images to:", args.out_dir)
    print("Saving metrics CSV to:", csv_path)

    # -----------------------------
    #  Dataset（test 也按 meta 流程，保证配套）
    # -----------------------------
    dataset_kwargs = dict(
        xyz_dir=args.xyz_dir,
        rawrgb_dir=args.rawrgb_dir,
        file_ext_xyz=".npy",
        file_ext_rawrgb=".npy",
        xyz_scale=1.0,
        rawrgb_scale=1.0,
        split="test",
    )

    if use_aux_meta:
        dataset_kwargs.update(
            meta_json_path=meta_json_path,
            use_meta=True,
        )
    else:
        # 不用 meta 就保持简单模式
        dataset_kwargs.update(
            meta_json_path=None,
            use_meta=False,
        )

    dataset = XYZ2RawRGBFullDataset(**dataset_kwargs)

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # -----------------------------
    #  构建模型并加载权重
    # -----------------------------
    if arch == "unet_lite":
        model = NETWORK_REGISTRY[arch](
            base_channels=base_channels,
            use_aux_meta=use_aux_meta,
            num_light=num_light,
            num_location=num_location,
        ).to(device)
    else:
        model = NETWORK_REGISTRY[arch](base_channels=base_channels).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # 记录所有样本的指标
    rows = []

    with torch.no_grad():
        pbar = tqdm(loader, desc="Inference & Viz", ncols=120)
        for i, batch in enumerate(pbar):
            xyz = batch["xyz"].to(device)           # (1, 3, H, W)
            rawrgb = batch["rawrgb"].to(device)     # (1, 3, H, W)
            stem = Path(batch["xyz_path"][0]).stem  # e.g. a0312-_DSC5579

            out = model(xyz)
            # 兼容有 aux_meta 的输出
            if isinstance(out, dict):
                pred = out["pred_raw"]
            else:
                pred = out

            gt = rawrgb[0].cpu().numpy().transpose(1, 2, 0)  # (H, W, 3)
            pr = pred[0].cpu().numpy().transpose(1, 2, 0)    # (H, W, 3)

            gt = np.clip(gt, 0.0, 1.0)
            pr = np.clip(pr, 0.0, 1.0)

            psnr = peak_signal_noise_ratio(gt, pr, data_range=1.0)
            ssim = structural_similarity(gt, pr, data_range=1.0, channel_axis=-1)

            trip = make_triptych(gt, pr, psnr, ssim, stem)
            out_path = Path(args.out_dir) / f"{stem}_trip.png"
            imwrite(str(out_path), trip)

            pbar.set_postfix({
                "PSNR": f"{psnr:.2f}",
                "SSIM": f"{ssim:.3f}",
            })

            print(f"[{i+1}/{len(dataset)}] {stem}: PSNR={psnr:.2f}, SSIM={ssim:.3f}")

            rows.append((stem, psnr, ssim))

    # 全局平均
    if len(rows) > 0:
        mean_psnr = sum(r[1] for r in rows) / len(rows)
        mean_ssim = sum(r[2] for r in rows) / len(rows)
    else:
        mean_psnr, mean_ssim = 0.0, 0.0

    # 写 CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "PSNR", "SSIM"])
        for stem, psnr, ssim in rows:
            writer.writerow([stem, f"{psnr:.6f}", f"{ssim:.6f}"])
        writer.writerow(["mean", f"{mean_psnr:.6f}", f"{mean_ssim:.6f}"])

    print("Done!")
    print(f"Mean PSNR={mean_psnr:.4f} dB, Mean SSIM={mean_ssim:.4f}")
    print(f"Metrics saved to: {csv_path}")


if __name__ == "__main__":
    main()
