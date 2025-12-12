#!/usr/bin/env python
import os
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from models.xyz2rawrgb_arch import NETWORK_REGISTRY


# =========================================================
# 基础工具
# =========================================================
def to_8bit(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, 0.0, 1.0)
    return (arr * 255.0 + 0.5).astype(np.uint8)


def diff_to_color(gt: np.ndarray, pred: np.ndarray, scale_mul: float = 5.0) -> np.ndarray:
    """
    gt, pred: (H, W, 3), [0,1]
    返回蓝->红的误差可视化 (H, W, 3)
    """
    diff = np.abs(gt - pred)
    err = np.sqrt(np.sum(diff ** 2, axis=2))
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


def make_triptych(gt_srgb, pred_srgb, title_stem=None):
    """
    gt_srgb, pred_srgb: (H, W, 3) float32, [0,1]
    输出: 三连图 (H, 3W, 3) uint8 以及 PSNR/SSIM
    """
    H, W, _ = gt_srgb.shape
    diff_color = diff_to_color(gt_srgb, pred_srgb)

    gt_png = to_8bit(gt_srgb)
    pr_png = to_8bit(pred_srgb)
    diff_png = to_8bit(diff_color)

    trip = np.concatenate([gt_png, pr_png, diff_png], axis=1)
    img = Image.fromarray(trip)
    draw = ImageDraw.Draw(img)

    # 字体
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=5)
    except Exception:
        try:
            font = ImageFont.truetype("arial.ttf", size=48)
        except Exception:
            font = ImageFont.load_default()

    line_spacing =8

    # 左中标题
    draw.text((20, 20), "GT JPEG", fill=(255, 255, 255), font=font)
    draw.text((W + 20, 20), "Pred (XYZ→RAW→ISP)", fill=(255, 255, 255), font=font)

    # 指标
    psnr = peak_signal_noise_ratio(gt_srgb, pred_srgb, data_range=1.0)
    ssim = structural_similarity(gt_srgb, pred_srgb, data_range=1.0, channel_axis=-1)

    lines = [
        "Diff",
        f"PSNR: {psnr:.2f} dB" if not np.isnan(psnr) else "PSNR: NaN",
        f"SSIM: {ssim:.3f}" if not np.isnan(ssim) else "SSIM: NaN",
        "(Blue = good, Red = bad)",
    ]
    x0 = 2 * W + 20
    y0 = 20
    for line in lines:
        draw.text((x0, y0), line, fill=(255, 255, 255), font=font)
        y0 += line_spacing

    if title_stem:
        draw.text((20, H - line_spacing), title_stem, fill=(255, 255, 255), font=font)

    return np.array(img), psnr, ssim


# =========================================================
# simple ISP: packed RGGB RAW(4ch) -> sRGB (3ch)
# =========================================================
def _to_array(x, ch=4):
    x = np.array(x, dtype=np.float32)
    if x.ndim == 0:
        x = np.full((ch,), float(x), dtype=np.float32)
    elif x.shape[0] != ch:
        raise ValueError(f"Expected length {ch}, got shape {x.shape}")
    return x


def _to_array(x, ch=4):
    x = np.array(x, dtype=np.float32)
    if x.ndim == 0:
        x = np.full((ch,), float(x), dtype=np.float32)
    elif x.shape[0] != ch:
        raise ValueError(f"Expected length {ch}, got shape {x.shape}")
    return x


def simple_ISP(
    raw4: np.ndarray,
    black_level=0.0,
    white_level=1.0,
    gamma: float = 2.2,
    wb_strength: float = 0.7,   # 0~1, 灰世界校正的强度
    saturation: float = 1.3,    # >1 提升饱和度
    contrast: float = 1.1,      # >1 提升对比度
    clip: bool = True,
) -> np.ndarray:
    """
    输入:
        raw4: (H, W, 4) packed RGGB, channels = [R, G1, G2, B]

    步骤:
        1) 黑白电平归一化
        2) R,G1,G2,B -> RAW-RGB (R, G=(G1+G2)/2, B)
        3) grey-world 自动 WB（可调强度）
        4) Nikon D700 ForwardMatrix2
        5) gamma
        6) sRGB 空间做饱和度 + 对比度增强
    """
    if raw4.ndim != 3 or raw4.shape[2] != 4:
        raise ValueError(f"simple_ISP expects (H,W,4), got {raw4.shape}")

    raw = raw4.astype(np.float32)

    # ------------ 1) 黑白电平归一化 ------------
    bl = _to_array(black_level, ch=4).reshape(1, 1, 4)
    wl = _to_array(white_level, ch=4).reshape(1, 1, 4)
    denom = np.maximum(wl - bl, 1e-6)
    raw_norm = (raw - bl) / denom
    if clip:
        raw_norm = np.clip(raw_norm, 0.0, 1.0)

    # ------------ 2) packed RGGB -> RAW-RGB ------------
    R = raw_norm[..., 0]
    G1 = raw_norm[..., 1]
    G2 = raw_norm[..., 2]
    B = raw_norm[..., 3]
    G = 0.5 * (G1 + G2)

    # ------------ 3) grey-world 自动 WB（带强度）------------
    mean_R = float(R.mean())
    mean_G = float(G.mean())
    mean_B = float(B.mean())
    eps = 1e-6
    gray = (mean_R + mean_G + mean_B) / 3.0

    gain_R_full = gray / max(mean_R, eps)
    gain_G_full = gray / max(mean_G, eps)
    gain_B_full = gray / max(mean_B, eps)

    # wb_strength = 1.0 -> 完全 grey-world
    # wb_strength = 0.0 -> 不做 WB
    gain_R = 1.0 + wb_strength * (gain_R_full - 1.0)
    gain_G = 1.0 + wb_strength * (gain_G_full - 1.0)
    gain_B = 1.0 + wb_strength * (gain_B_full - 1.0)

    R_wb = R * gain_R
    G_wb = G * gain_G
    B_wb = B * gain_B
    rgb = np.stack([R_wb, G_wb, B_wb], axis=-1)

    if clip:
        rgb = np.clip(rgb, 0.0, 1.0)

    # ------------ 4) Nikon D700 ForwardMatrix2 ------------
    color_matrix = np.array(
        [
            [0.7344,  0.2281,  0.0017],
            [0.3736,  0.7720, -0.1457],
            [0.0568, -0.0994,  0.8677],
        ],
        dtype=np.float32
    )

    rgb_cam = rgb.reshape(-1, 3)
    rgb_mat = rgb_cam @ color_matrix.T
    rgb_mat = rgb_mat.reshape(rgb.shape)

    if clip:
        rgb_mat = np.clip(rgb_mat, 0.0, 1.0)

    # ------------ 5) gamma ------------
    if gamma is not None and gamma > 0:
        rgb_mat = np.clip(rgb_mat, 0.0, 1.0)
        rgb_mat = np.power(rgb_mat, 1.0 / gamma)

    if clip:
        rgb_mat = np.clip(rgb_mat, 0.0, 1.0)

    # ------------ 6) sRGB 域做饱和度 + 对比度增强 ------------
    # 6.1 提升饱和度（基于 luma + chroma）
    if saturation is not None and saturation != 1.0:
        # Rec.709 luma
        Y = 0.2126 * rgb_mat[..., 0] + 0.7152 * rgb_mat[..., 1] + 0.0722 * rgb_mat[..., 2]
        Y = Y[..., None]  # (H,W,1)
        rgb_mat = Y + saturation * (rgb_mat - Y)
        if clip:
            rgb_mat = np.clip(rgb_mat, 0.0, 1.0)

    # 6.2 提升对比度（简单线性对比度）
    if contrast is not None and contrast != 1.0:
        rgb_mat = (rgb_mat - 0.5) * contrast + 0.5
        if clip:
            rgb_mat = np.clip(rgb_mat, 0.0, 1.0)

    return rgb_mat.astype(np.float32)




def rawrgb_to_packed_rggb(rawrgb: np.ndarray) -> np.ndarray:
    """
    RAW-RGB (R,G,B) -> packed RGGB 4 通道
    反向你训练前的逻辑：
        R = R, G = (G1+G2)/2, B = B
    现在构造:
        ch0 (R) = R
        ch1 (G1) = G
        ch2 (G2) = G
        ch3 (B) = B
    """
    assert rawrgb.ndim == 3 and rawrgb.shape[2] == 3, f"Expect (H,W,3), got {rawrgb.shape}"
    H, W, _ = rawrgb.shape
    R = rawrgb[..., 0]
    G = rawrgb[..., 1]
    B = rawrgb[..., 2]

    raw4 = np.zeros((H, W, 4), dtype=rawrgb.dtype)
    raw4[..., 0] = R
    raw4[..., 1] = G
    raw4[..., 2] = G
    raw4[..., 3] = B
    return raw4


# =========================================================
# 只读 XYZ 的 Dataset
# =========================================================
class XYZOnlyDataset(Dataset):
    """
    只读 XYZ 的简易 Dataset：
      - xyz_dir 下是 *.npy
      - 每个 npy 形状为 (H, W, 3) 或 (3, H, W)，数值范围已经是 [0,1]
    """

    def __init__(self, xyz_dir: str, file_ext_xyz: str = ".npy"):
        self.xyz_dir = Path(xyz_dir)
        self.file_ext_xyz = file_ext_xyz

        if not self.xyz_dir.is_dir():
            raise RuntimeError(f"xyz_dir is not a directory: {self.xyz_dir}")

        self.xyz_paths = sorted(self.xyz_dir.glob(f"*{self.file_ext_xyz}"))
        if len(self.xyz_paths) == 0:
            raise RuntimeError(f"No XYZ npy found in {self.xyz_dir} with ext {self.file_ext_xyz}")

        print(f"[XYZOnlyDataset] Found {len(self.xyz_paths)} xyz npy files in {self.xyz_dir}")

    def __len__(self):
        return len(self.xyz_paths)

    def __getitem__(self, idx):
        xyz_path = self.xyz_paths[idx]
        arr = np.load(xyz_path).astype(np.float32)

        # 支持 (H, W, 3) 或 (3, H, W)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            arr = arr.transpose(2, 0, 1)  # (3, H, W)
        elif arr.ndim == 3 and arr.shape[0] == 3:
            pass  # already (3, H, W)
        else:
            raise RuntimeError(
                f"Unexpected xyz shape {arr.shape} in {xyz_path}, "
                f"expect (H, W, 3) or (3, H, W)"
            )

        xyz = torch.from_numpy(arr)  # (3, H, W)
        return {
            "xyz": xyz,
            "xyz_path": str(xyz_path),
        }


# =========================================================
# 主逻辑：XYZ -> RAW-RGB -> RAW4 -> ISP -> sRGB vs JPEG
# =========================================================
def main():
    parser = argparse.ArgumentParser(
        description="Full pipeline: pred_XYZ -> StageB -> RAW-RGB -> simple ISP -> sRGB vs JPEG triptych"
    )
    parser.add_argument("--xyz_dir", type=str, required=True,
                        help="dir of XYZ npy (e.g., *_pred_xyz.npy)")
    parser.add_argument("--jpeg_dir", type=str, required=True,
                        help="dir of original JPEG images")
    parser.add_argument("--ckpt", type=str, required=True,
                        help="StageB checkpoint path (best.pth)")
    parser.add_argument("--out_dir", type=str, required=True,
                        help="output directory for npy/png")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--base_channels", type=int, default=-1)
    parser.add_argument("--arch", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--csv_path", type=str, default=None,
                        help="optional CSV for metrics, default: out_dir/metrics.csv")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.csv_path is None:
        csv_path = out_dir / "metrics.csv"
    else:
        csv_path = Path(args.csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # -----------------------------
    # Load checkpoint
    # -----------------------------
    try:
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(args.ckpt, map_location=device)

    train_args = ckpt.get("args", {})

    # arch
    if args.arch is not None:
        arch = args.arch
    else:
        arch = train_args.get("arch", "simple")

    if arch not in NETWORK_REGISTRY:
        raise ValueError(f"Unknown arch '{arch}'. Available: {list(NETWORK_REGISTRY.keys())}")

    # base_channels
    if args.base_channels > 0:
        base_channels = args.base_channels
    else:
        base_channels = train_args.get("base_channels", 32)

    # aux meta（这里只是保持和 ckpt 一致，forward 仍然只给 xyz）
    if arch == "unet_lite":
        use_aux_meta = bool(train_args.get("use_aux_meta", False))
        num_light = int(train_args.get("num_light", 3))
        num_location = int(train_args.get("num_location", 2))
    else:
        use_aux_meta = False
        num_light = None
        num_location = None

    print(f"Loaded checkpoint from: {args.ckpt}")
    print(f"Using arch        = '{arch}'")
    print(f"base_channels     = {base_channels}")
    print(f"use_aux_meta      = {use_aux_meta}")
    print(f"xyz_dir           = {args.xyz_dir}")
    print(f"jpeg_dir          = {args.jpeg_dir}")
    print(f"out_dir           = {out_dir}")
    print(f"csv_path          = {csv_path}")

    # -----------------------------
    # Dataset & DataLoader
    # -----------------------------
    dataset = XYZOnlyDataset(
        xyz_dir=args.xyz_dir,
        file_ext_xyz=".npy",
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # -----------------------------
    # Build model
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

    jpeg_dir = Path(args.jpeg_dir)

    # -----------------------------
    # Inference + ISP + Compare
    # -----------------------------
    rows = []
    with torch.no_grad():
        pbar = tqdm(loader, desc="XYZ->RAW->ISP->JPEG compare", ncols=120)
        for batch in pbar:
            xyz = batch["xyz"].to(device)  # (1,3,H,W)
            xyz_path = Path(batch["xyz_path"][0])
            xyz_stem = xyz_path.stem          # e.g. n01440764_18_pred_xyz

            # 映射到 JPEG 基名
            if xyz_stem.endswith("_pred_xyz"):
                base_stem = xyz_stem[:-len("_pred_xyz")]
            else:
                base_stem = xyz_stem

            # 找 JPEG
            jpeg_path = jpeg_dir / f"{base_stem}.JPEG"
            if not jpeg_path.exists():
                jpeg_path = jpeg_dir / f"{base_stem}.jpg"
            if not jpeg_path.exists():
                jpeg_path = jpeg_dir / f"{base_stem}.jpeg"
            if not jpeg_path.exists():
                print(f"[WARN] JPEG not found for {base_stem}, skip")
                continue

            # --- 1) GT JPEG -> [0,1] sRGB
            gt_img = Image.open(jpeg_path).convert("RGB")
            gt_srgb = np.asarray(gt_img).astype(np.float32) / 255.0

            # --- 2) StageB 推理: XYZ -> RAW-RGB
            out = model(xyz)
            if isinstance(out, dict):
                pred = out.get("pred_raw", None)
                if pred is None:
                    raise KeyError("Model output dict does not contain 'pred_raw'")
            else:
                pred = out

            pr = pred[0].cpu().numpy().transpose(1, 2, 0)  # (H,W,3)
            pr = np.clip(pr, 0.0, 1.0)

            # 保存 RAW-RGB npy（可选）
            rawrgb_npy_path = out_dir / f"{base_stem}_pred_rawrgb.npy"
            np.save(rawrgb_npy_path, pr)

            # --- 3) RAW-RGB -> packed RGGB RAW4
            raw4 = rawrgb_to_packed_rggb(pr)

            # --- 4) simple ISP
            pred_srgb = simple_ISP(
                raw4,
                black_level=0.0,
                white_level=1.0,
                gamma=2.2,
                wb_strength=0.7,   # 可以试 0.5 / 0.8
                saturation=1.3,    # 可以试 1.4 / 1.5
                contrast=1.1,      # 可以试 1.2
            )

            # 尺寸对齐：把 pred resize 到 JPEG 尺寸
            H_gt, W_gt = gt_srgb.shape[:2]
            H_pr, W_pr = pred_srgb.shape[:2]
            if (H_gt, W_gt) != (H_pr, W_pr):
                pred_img = Image.fromarray(to_8bit(pred_srgb)).resize((W_gt, H_gt), Image.BILINEAR)
                pred_srgb = np.asarray(pred_img).astype(np.float32) / 255.0

            # 保存 ISP 后 sRGB
            isp_png_path = out_dir / f"{base_stem}_pred_isp_srgb.png"
            Image.fromarray(to_8bit(pred_srgb)).save(isp_png_path)

            # --- 5) 三连图 + 指标
            trip, psnr, ssim = make_triptych(gt_srgb, pred_srgb, title_stem=base_stem)
            trip_path = out_dir / f"{base_stem}_jpeg_vs_predISP_trip.png"
            Image.fromarray(trip).save(trip_path)

            pbar.set_postfix({"PSNR": f"{psnr:.2f}", "SSIM": f"{ssim:.3f}"})
            print(f"{base_stem}: PSNR={psnr:.2f}, SSIM={ssim:.3f}")

            rows.append((base_stem, psnr, ssim))

    # -----------------------------
    # 全局均值 + CSV
    # -----------------------------
    if rows:
        mean_psnr = sum(r[1] for r in rows) / len(rows)
        mean_ssim = sum(r[2] for r in rows) / len(rows)
    else:
        mean_psnr, mean_ssim = 0.0, 0.0

    with open(csv_path, "w", newline="") as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(["filename", "PSNR", "SSIM"])
        for stem, psnr, ssim in rows:
            writer.writerow([stem, f"{psnr:.6f}", f"{ssim:.6f}"])
        writer.writerow(["mean", f"{mean_psnr:.6f}", f"{mean_ssim:.6f}"])

    print("Done!")
    print(f"Mean PSNR={mean_psnr:.4f} dB, Mean SSIM={mean_ssim:.4f}")
    print(f"Metrics saved to: {csv_path}")
    print(f"All images saved to: {out_dir}")


if __name__ == "__main__":
    main()
