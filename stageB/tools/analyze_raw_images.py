#!/usr/bin/env python
import os
import sys
from pathlib import Path
import textwrap

import numpy as np
import rawpy
import imageio.v2 as imageio


# 你现在这两个目录，可以在这里改
DEFAULT_DIRS = [
    "/data/umihebi0/users/z-hu/AgentRAW/CCMNet/raw_nus3_canon1",
    "/data/umihebi0/users/z-hu/AgentRAW/CCMNet/raw_nus3_sony",
]

RAW_EXTS = {".cr2", ".CR2", ".arw", ".ARW", ".dng", ".DNG"}


def get_bayer_pattern_str(raw: rawpy.RawPy) -> str:
    """
    根据 raw.raw_pattern (2x2 index) 和 color_desc 构造 Bayer pattern 字符串。
    例如返回：
      "R G\nG B  (compact: RGGB)"
    """
    pattern = raw.raw_pattern  # 2x2, 每个元素是颜色索引
    colors = raw.color_desc
    if isinstance(colors, bytes):
        colors = colors.decode("ascii", errors="ignore")

    mat = [[colors[pattern[r, c]] for c in range(2)] for r in range(2)]
    pattern_str = f"{mat[0][0]} {mat[0][1]}\n{mat[1][0]} {mat[1][1]}"
    compact_str = "".join(mat[0] + mat[1])  # RGGB / BGGR / GRBG / GBRG ...
    return f"{pattern_str}  (compact: {compact_str})"


def simple_block_demosaic_bayer(raw_visible: np.ndarray, raw: rawpy.RawPy) -> np.ndarray:
    """
    最简单的 block 级 demosaic：
    - 假设 raw_visible 是 (H, W) 的 2D Bayer mosaic
    - 按 2x2 block：
        R = 唯一红色像素
        B = 唯一蓝色像素
        G = 两个绿色像素的平均
      然后这组 (R,G,B) 复制给该 2x2 block 内的所有像素
    - 输出：RGB-RAW, 形状 (H, W, 3)

    如果 H 或 W 是奇数，会裁掉最后一行/列。
    """
    if raw_visible.ndim != 2:
        raise ValueError(f"simple_block_demosaic_bayer expects 2D array, got shape {raw_visible.shape}")

    H, W = raw_visible.shape
    H2 = H - (H % 2)
    W2 = W - (W % 2)
    if H2 != H or W2 != W:
        print(f"  [simple_demosaic] Cropping from ({H}, {W}) to even size ({H2}, {W2})")
        raw_visible = raw_visible[:H2, :W2]
        H, W = H2, W2

    pattern = raw.raw_pattern  # 2x2 indices
    colors = raw.color_desc
    if isinstance(colors, bytes):
        colors = colors.decode("ascii", errors="ignore")

    color_tile = np.array(
        [[colors[pattern[r, c]] for c in range(2)] for r in range(2)]
    )  # 例如 [['R','G'],['G','B']]

    # 下采样视图 (每个代表所有 2x2 block 中的某个角)
    tl = raw_visible[0::2, 0::2]
    tr = raw_visible[0::2, 1::2]
    bl = raw_visible[1::2, 0::2]
    br = raw_visible[1::2, 1::2]

    # block 网格大小
    h2, w2 = tl.shape

    # 先在 block 网格上计算 Rb, Gb, Bb，然后再 upsample 回原分辨率
    Rb = np.zeros_like(tl, dtype=np.float32)
    Gb = np.zeros_like(tl, dtype=np.float32)
    Bb = np.zeros_like(tl, dtype=np.float32)

    # --- R 通道 ---
    if color_tile[0, 0] == "R":
        Rb = tl
    elif color_tile[0, 1] == "R":
        Rb = tr
    elif color_tile[1, 0] == "R":
        Rb = bl
    elif color_tile[1, 1] == "R":
        Rb = br
    else:
        raise RuntimeError(f"Unexpected Bayer pattern (no 'R' in 2x2 tile): {color_tile}")

    # --- B 通道 ---
    if color_tile[0, 0] == "B":
        Bb = tl
    elif color_tile[0, 1] == "B":
        Bb = tr
    elif color_tile[1, 0] == "B":
        Bb = bl
    elif color_tile[1, 1] == "B":
        Bb = br
    else:
        raise RuntimeError(f"Unexpected Bayer pattern (no 'B' in 2x2 tile): {color_tile}")

    # --- G 通道（两个 G 像素平均）---
    g_vals = []
    if color_tile[0, 0] == "G":
        g_vals.append(tl)
    if color_tile[0, 1] == "G":
        g_vals.append(tr)
    if color_tile[1, 0] == "G":
        g_vals.append(bl)
    if color_tile[1, 1] == "G":
        g_vals.append(br)

    if len(g_vals) == 2:
        Gb = (g_vals[0].astype(np.float32) + g_vals[1].astype(np.float32)) / 2.0
    else:
        # 正常 Bayer 一定有两个 G，如果不是就直接用 0 占位
        print(f"  [simple_demosaic] Warning: expected 2 Gs, got {len(g_vals)} in {color_tile}, using zeros.")
        Gb = np.zeros_like(tl, dtype=np.float32)

    # --- 把 block 网格 upsample 回原尺寸 ---
    R_full = np.repeat(np.repeat(Rb, 2, axis=0), 2, axis=1)
    G_full = np.repeat(np.repeat(Gb, 2, axis=0), 2, axis=1)
    B_full = np.repeat(np.repeat(Bb, 2, axis=0), 2, axis=1)

    # 合并为 (H, W, 3)
    rgb_float = np.stack([R_full, G_full, B_full], axis=-1)  # float32

    # 保持和原 RAW 同样的整型范围
    if np.issubdtype(raw_visible.dtype, np.integer):
        info = np.iinfo(raw_visible.dtype)
        rgb_float = np.clip(rgb_float, info.min, info.max)
        rgb_raw = rgb_float.astype(raw_visible.dtype)
    else:
        rgb_raw = rgb_float

    return rgb_raw


def save_rgbraw_npy_and_png(
    rgb_raw: np.ndarray,
    raw_visible_dtype,
    black_level,
    white_level,
    raw_path: Path,
):
    """
    - 把 RGB-RAW 保存为 .npy
    - 做一个非常简易的可视化，保存 .png
    """
    # 1) 保存 .npy
    npy_path = raw_path.with_suffix(raw_path.suffix + ".rgbraw.npy")
    try:
        np.save(npy_path, rgb_raw)
        print(f"  [save] Saved RGB-RAW npy to: {npy_path}")
    except Exception as e:
        print(f"  [save] Failed to save npy: {e}")

    # 2) 可视化保存 .png
    rgb = rgb_raw.astype(np.float32)

    # 黑电平 / 白电平：非常粗糙的 quick view
    if black_level is not None:
        # black_level 通常是长度为 4 的数组，简单取平均
        bl = float(np.mean(black_level))
    else:
        bl = 0.0

    if white_level is not None:
        wl = float(white_level)
    else:
        wl = float(np.max(rgb)) if np.max(rgb) > 0 else 1.0

    denom = max(wl - bl, 1e-6)
    rgb_norm = (rgb - bl) / denom
    rgb_norm = np.clip(rgb_norm, 0.0, 1.0)

    # 转为 uint8
    rgb_u8 = (rgb_norm * 255.0 + 0.5).astype(np.uint8)

    png_path = raw_path.with_suffix(raw_path.suffix + ".rgbraw.png")
    try:
        imageio.imwrite(png_path, rgb_u8)
        print(f"  [save] Saved RGB-RAW quick-view PNG to: {png_path}")
    except Exception as e:
        print(f"  [save] Failed to save png: {e}")


def analyze_one_image(path: Path, save_txt: bool = True):
    print("=" * 80)
    print(f"Analyzing: {path}")

    rgb_raw_patch4x4_str = "N/A (simple demosaic skipped)"

    try:
        with rawpy.imread(str(path)) as raw:
            # 尺寸：尽量用 raw_image_visible
            raw_visible = raw.raw_image_visible
            shape = raw_visible.shape  # 可能是 (H, W) 或 (H, W, C)
            if raw_visible.ndim == 2:
                H, W = raw_visible.shape
                C = 1
            else:
                H, W, C = raw_visible.shape

            # Bayer pattern
            try:
                bayer_pattern = get_bayer_pattern_str(raw)
            except Exception as e:
                bayer_pattern = f"Failed to get Bayer pattern: {e}"

            # 黑白电平
            try:
                black_level = raw.black_level_per_channel
            except Exception:
                black_level = None

            try:
                white_level = raw.white_level
            except Exception:
                white_level = int(np.iinfo(raw_visible.dtype).max)

            # 左上角 4x4（原始 Bayer 原图，来自 raw_image_visible）
            patch = np.array(raw_visible[:4, :4])

            # --- 简单 demosaic 到 RGB-RAW，并取左上角 4x4 + 保存 .npy & .png ---
            if raw_visible.ndim == 2:
                try:
                    rgb_raw = simple_block_demosaic_bayer(raw_visible, raw)
                    rgb_raw_patch4x4 = rgb_raw[:4, :4, :]  # 形状 (4,4,3)
                    rgb_raw_patch4x4_str = str(rgb_raw_patch4x4)

                    # 保存 RGB-RAW npy 和 PNG quick view
                    save_rgbraw_npy_and_png(
                        rgb_raw=rgb_raw,
                        raw_visible_dtype=raw_visible.dtype,
                        black_level=black_level,
                        white_level=white_level,
                        raw_path=path,
                    )
                except Exception as e:
                    rgb_raw_patch4x4_str = f"simple demosaic failed: {e}"
            else:
                rgb_raw_patch4x4_str = (
                    "raw_image_visible is not 2D Bayer (ndim != 2), skip simple demosaic."
                )

    except Exception as e:
        print(f"!! Failed to read {path}: {e}")
        return

    # 整理信息为字符串，方便打印和保存
    info_lines = []
    info_lines.append(f"Image path: {path}")
    info_lines.append("")
    info_lines.append(f"Shape (raw_image_visible): {shape}  (H={H}, W={W}, C={C})")
    info_lines.append("")
    info_lines.append("Bayer pattern:")
    info_lines.append(textwrap.indent(bayer_pattern, prefix="  "))
    info_lines.append("")
    info_lines.append(f"Black level per channel: {black_level}")
    info_lines.append(f"White level: {white_level}")
    info_lines.append("")
    info_lines.append("Top-left 4x4 patch (Bayer raw_image_visible):")
    info_lines.append(str(patch))
    info_lines.append("")
    info_lines.append("Top-left 4x4 patch AFTER simple block demosaic (RGB-RAW, HxWx3):")
    info_lines.append(rgb_raw_patch4x4_str)

    info_text = "\n".join(info_lines)

    # 打印到终端
    print(info_text)

    # 保存为文本文件（和 RAW 同目录，名字类似 xxx_info.txt）
    if save_txt:
        txt_path = path.with_suffix(path.suffix + ".info.txt")
        try:
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(info_text + "\n")
            print(f"-- Saved info to: {txt_path}")
        except Exception as e:
            print(f"!! Failed to save txt for {path}: {e}")


def find_raw_files(root_dirs):
    files = []
    for d in root_dirs:
        d = Path(d)
        if not d.is_dir():
            print(f"Warning: {d} is not a directory or does not exist, skip.")
            continue
        for p in sorted(d.iterdir()):
            if p.suffix in RAW_EXTS and p.is_file():
                files.append(p)
    return files


def main():
    # 如果你想从命令行传路径，可以用：
    #   python analyze_raw_images_with_demosaic_save.py /path/to/dir1 /path/to/dir2 ...
    # 否则就用 DEFAULT_DIRS
    if len(sys.argv) > 1:
        root_dirs = sys.argv[1:]
    else:
        root_dirs = DEFAULT_DIRS

    print("Root dirs:")
    for d in root_dirs:
        print("  ", d)
    print()

    files = find_raw_files(root_dirs)
    if not files:
        print("No RAW files found under given directories.")
        return

    print(f"Found {len(files)} RAW files.")
    for f in files:
        analyze_one_image(f, save_txt=True)


if __name__ == "__main__":
    main()
