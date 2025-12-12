#!/usr/bin/env python
import os
import argparse
import json
import subprocess
from pathlib import Path
from functools import partial
import multiprocessing as mp

import numpy as np
import rawpy
from tqdm import tqdm

try:
    from imageio import imwrite  # imageio.v2.imwrite
except ImportError:
    from PIL import Image
    def imwrite(path, arr):
        img = Image.fromarray(arr)
        img.save(path)


def get_black_white_and_orientation(dng_path):
    """
    用 exiftool 提取 BlackLevel / WhiteLevel / Orientation。
    返回: (black_level, white_level, orientation)
    orientation: EXIF Orientation 数字 (1–8)，默认 1（不旋转）
    """
    cmd = [
        "exiftool",
        "-BlackLevel",
        "-WhiteLevel",
        "-Orientation#",
        "-json",
        str(dng_path),
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        print(f"[WARN] exiftool failed for {dng_path}, stderr:\n{proc.stderr}")
        return 23.0, 16383.0, 1  # 默认值

    data = json.loads(proc.stdout)[0]

    def parse_scalar(v, default):
        if v is None:
            return default
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, list) and len(v) > 0:
            try:
                return float(v[0])
            except Exception:
                return default
        if isinstance(v, str):
            parts = v.replace(",", " ").split()
            try:
                return float(parts[0])
            except Exception:
                return default
        return default

    black_level = parse_scalar(data.get("BlackLevel", None), 0.0)
    white_level = parse_scalar(data.get("WhiteLevel", None), 16383.0)

    # Orientation: 同时尝试 "Orientation#" 和 "Orientation"
    ori_raw = None
    if "Orientation#" in data:
        ori_raw = data["Orientation#"]
    elif "Orientation" in data:
        ori_raw = data["Orientation"]

    orientation = 1
    if ori_raw is not None:
        try:
            if isinstance(ori_raw, (int, float)):
                orientation = int(ori_raw)
            elif isinstance(ori_raw, str):
                orientation = int(ori_raw.strip().split()[0])
            elif isinstance(ori_raw, list) and len(ori_raw) > 0:
                orientation = int(ori_raw[0])
        except Exception:
            orientation = 1

    return black_level, white_level, orientation


def simple_bayer_to_rawrgb(bayer, pattern="RGGB"):
    """
    简单 RGGB Bayer -> RAW-RGB。
    输入:
        bayer: (H, W), float32, [0,1]
    输出:
        rgb:   (H, W, 3), float32, [0,1]
    """
    bayer = np.asarray(bayer)
    assert bayer.ndim == 2, f"simple_bayer_to_rawrgb expects 2D Bayer, got shape {bayer.shape}"

    H, W = bayer.shape
    assert H % 2 == 0 and W % 2 == 0

    # 假设 RGGB:
    #   R G
    #   G B
    R  = bayer[0::2, 0::2]
    G1 = bayer[0::2, 1::2]
    G2 = bayer[1::2, 0::2]
    B  = bayer[1::2, 1::2]

    def up2(x):
        return np.repeat(np.repeat(x, 2, axis=0), 2, axis=1)

    R_full  = up2(R)
    G1_full = up2(G1)
    G2_full = up2(G2)
    B_full  = up2(B)

    G_full = 0.5 * (G1_full + G2_full)

    rgb = np.stack([R_full, G_full, B_full], axis=-1)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def orientation_to_str(o):
    mapping = {
        1: "normal",
        2: "flip horizontal",
        3: "rotate 180",
        4: "flip vertical",
        5: "flip horizontal + rotate 90CCW",
        6: "rotate 90CW",
        7: "flip horizontal + rotate 90CW",
        8: "rotate 90CCW",
    }
    return mapping.get(o, "unknown")


def apply_orientation_rgb(rgb, orientation):
    """
    按 EXIF Orientation 对 RAW-RGB (H, W, 3) 做旋转/翻转。
    注意：这里是在 demosaic 之后对 RGB 处理，避免弄乱 CFA pattern。
    """
    if orientation is None or orientation == 1:
        return rgb

    if orientation == 2:       # 水平翻转
        return np.fliplr(rgb)
    elif orientation == 3:     # 180°
        return np.rot90(rgb, 2)
    elif orientation == 4:     # 垂直翻转
        return np.flipud(rgb)
    elif orientation == 5:     # 水平翻转 + 90°CCW
        return np.rot90(np.fliplr(rgb), 1)
    elif orientation == 6:     # 90°CW
        return np.rot90(rgb, 3)
    elif orientation == 7:     # 水平翻转 + 90°CW
        return np.rot90(np.fliplr(rgb), 3)
    elif orientation == 8:     # 90°CCW
        return np.rot90(rgb, 1)
    else:
        return rgb


def save_visual_png(rgb, out_png_path):
    """
    把 RAW-RGB (H, W, 3) float32 [0,1] 保存成 PNG。
    不做 gamma，只做线性映射到 [0,255]。
    """
    rgb_clipped = np.clip(rgb, 0.0, 1.0)
    img_8bit = (rgb_clipped * 255.0 + 0.5).astype(np.uint8)
    imwrite(str(out_png_path), img_8bit)


def save_patches(rgb, out_patch_dir, patch_size=128):
    """
    对 (H, W, 3) RAW-RGB 做非重叠 tiling，每个 patch 存成一个 .npy。
    patch 文件名: patch_yYYYY_xXXXX.npy
    """
    H, W, C = rgb.shape
    assert C == 3
    out_patch_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for y in range(0, H - patch_size + 1, patch_size):
        for x in range(0, W - patch_size + 1, patch_size):
            patch = rgb[y:y+patch_size, x:x+patch_size, :]
            patch_path = out_patch_dir / f"patch_y{y:04d}_x{x:04d}.npy"
            np.save(patch_path, patch.astype(np.float32))
            count += 1
    return count


def process_one_dng(dng_path, out_root, patch_size=128,
                    overwrite=False, save_patches_flag=False):
    """
    单张 DNG:
      1) exiftool 取 black/white/orientation
      2) rawpy 读 raw_image_visible
         - 若为 2D: 当作 Bayer，用 simple_bayer_to_rawrgb
         - 若为 3D 且 C>=3: 当作多通道 RAW（例如三星手机），取前三个通道直接当 RAW-RGB
      3) 归一化 -> (可选 demosaic) -> RAW-RGB
      4) 按 Orientation 旋转/翻转 RAW-RGB
      5) 保存 full .npy / PNG
      6) 若 save_patches_flag=True，则额外保存 patches
    """
    dng_path = Path(dng_path)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    stem = dng_path.stem
    out_npy_full = out_root / f"{stem}_full.npy"
    out_png = out_root / f"{stem}.png"
    out_patch_dir = out_root / f"{stem}_patches"

    # 判断是否已存在
    if save_patches_flag:
        if out_npy_full.exists() and out_png.exists() and out_patch_dir.exists() and not overwrite:
            return
    else:
        if out_npy_full.exists() and out_png.exists() and not overwrite:
            return

    # 1) EXIF
    black_level, white_level, orientation = get_black_white_and_orientation(dng_path)

    # 2) rawpy 读取 raw_image_visible（可能是 2D 或 3D）
    with rawpy.imread(str(dng_path)) as raw:
        raw_vis = raw.raw_image_visible.copy().astype(np.float32)

    # -------------------------
    # 分支 1：传统 2D Bayer 相机（例如 Nikon）
    # -------------------------
    if raw_vis.ndim == 2:
        print(f"[INFO] {stem}: 2D Bayer RAW, "
              f"black={black_level}, white={white_level}, "
              f"orientation={orientation} ({orientation_to_str(orientation)})")

        # 3) 黑白场归一化 [0,1]
        bayer_norm = (raw_vis - black_level) / (white_level - black_level)
        bayer_norm = np.clip(bayer_norm, 0.0, 1.0)

        # 4) demosaic: Bayer -> RAW-RGB（仍为 sensor 坐标方向）
        rgb = simple_bayer_to_rawrgb(bayer_norm, pattern="RGGB")

    # -------------------------
    # 分支 2：三星等 3D RAW，相当于多 plane RAW
    # 例如 Galaxy Z Flip7: (H, W, 4)，前三个通道有效，第四通道全 0
    # -------------------------
    elif raw_vis.ndim == 3 and raw_vis.shape[2] >= 3:
        H, W, C = raw_vis.shape
        print(f"[INFO] {stem}: 3D RAW visible shape={raw_vis.shape}, "
              f"taking first 3 channels as RAW-RGB. "
              f"black={black_level}, white={white_level}, "
              f"orientation={orientation} ({orientation_to_str(orientation)})")

        # 取前三个通道 (H, W, 3) 作为 RAW-RGB
        rgb_raw = raw_vis[..., :3]  # float32

        # 黑白场归一化 [0,1]，这里用统一的 scalar black/white
        rgb = (rgb_raw - black_level) / (white_level - black_level)
        rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)

    else:
        raise ValueError(f"[ERROR] {stem}: unexpected raw_image_visible shape {raw_vis.shape}")

    # 5) 按 Orientation 对 RAW-RGB 做旋转/翻转，使其与 raw.postprocess 输出方向一致
    rgb = apply_orientation_rgb(rgb, orientation)

    # 6) 保存 full .npy
    np.save(out_npy_full, rgb.astype(np.float32))

    # 7) 保存 PNG 可视化
    save_visual_png(rgb, out_png)

    # 8) 视情况保存 patch .npy
    if save_patches_flag:
        n_patches = save_patches(rgb, out_patch_dir, patch_size=patch_size)
        print(f"[INFO] {stem}: saved {n_patches} patches to {out_patch_dir}")
    else:
        print(f"[INFO] {stem}: saved full npy + png (no patches)")


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess DNG (Bayer or multi-plane RAW) -> RAW-RGB full .npy + PNG (+ optional patches, Orientation only)"
    )
    parser.add_argument("--input_dir", type=str,
                        default="/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/raw_test3")
    parser.add_argument("--output_dir", type=str,
                        default="/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/rawrgb_test3")
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--max_images", type=int, default=0,
                        help="0=全部处理；N=仅处理前 N 张")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save_patches", action="store_true",
                        help="如果设置该开关，则额外保存 non-overlap patches 为 .npy；默认只保存 full .npy + .png")
    parser.add_argument("--num_workers", type=int, default=1,
                        help="并行处理的进程数，1 或 0 = 串行，>=2 = 使用 multiprocessing")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    dng_paths = sorted(input_dir.glob("*.dng"))
    if len(dng_paths) == 0:
        raise RuntimeError(f"No .dng files found in {input_dir}")

    # max_images=0 → 全部；N>0 → 前 N 张
    if args.max_images and args.max_images > 0:
        dng_paths = dng_paths[:args.max_images]

    print(f"Found {len(dng_paths)} DNG files to process.")
    print(f"Input dir:   {input_dir}")
    print(f"Output dir:  {args.output_dir}")
    print(f"Patch size:  {args.patch_size}")
    print(f"Save patches:{args.save_patches}")
    print(f"Num workers: {args.num_workers}")

    worker_fn = partial(
        process_one_dng,
        out_root=args.output_dir,
        patch_size=args.patch_size,
        overwrite=args.overwrite,
        save_patches_flag=args.save_patches,
    )

    if args.num_workers is None or args.num_workers <= 1:
        # 串行版本
        for p in tqdm(dng_paths):
            worker_fn(p)
    else:
        # 多进程版本
        ctx = mp.get_context("fork")  # Linux 上用 fork 一般 OK
        with ctx.Pool(processes=args.num_workers) as pool:
            list(tqdm(pool.imap_unordered(worker_fn, dng_paths), total=len(dng_paths)))

    print("All done.")


if __name__ == "__main__":
    main()
