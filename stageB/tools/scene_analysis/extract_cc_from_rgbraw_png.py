#!/usr/bin/env python
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.io import loadmat
import imageio.v2 as imageio


# =========================================================
# 配置区：相机 → gt.mat、RGB-RAW PNG 目录、官方 sRGB 目录
# =========================================================
CAMERA_CONFIGS = [
    {
        "name": "SonyA57",
        "mat_path": "/data/umihebi0/users/z-hu/AgentRAW/CCMNet/SonyA57_gt.mat",
        "png_dir": "/data/umihebi0/users/z-hu/AgentRAW/CCMNet/raw_nus3_sony",      # *.rgbraw.png / *.rgbraw.npy
        "srgb_dir": "/data/umihebi0/users/z-hu/AgentRAW/CCMNet/sRGB_nus3_sony",    # 官方 sRGB
    },
    {
        "name": "Canon1DsMkIII",
        "mat_path": "/data/umihebi0/users/z-hu/AgentRAW/CCMNet/Canon1DsMkIII_gt.mat",
        "png_dir": "/data/umihebi0/users/z-hu/AgentRAW/CCMNet/raw_nus3_canon1",
        "srgb_dir": "/data/umihebi0/users/z-hu/AgentRAW/CCMNet/sRGB_nus3_canon1",
    },
]

RGBRAW_PNG_SUFFIX = ".rgbraw.png"
SRGB_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]


# =========================================================
# 解析 gt.mat
# =========================================================
def _parse_all_image_names(mat_dict) -> List[str]:
    if "all_image_names" not in mat_dict:
        raise KeyError("gt.mat 中没有 all_image_names 字段")

    raw_names = mat_dict["all_image_names"].squeeze()
    names: List[str] = []
    for item in raw_names:
        if isinstance(item, np.ndarray):
            if item.size == 0:
                names.append("")
            else:
                names.append(str(item.squeeze()))
        else:
            names.append(str(item))
    return names


def _parse_cc_coords(mat_dict, num_images: int) -> Tuple[np.ndarray, bool]:
    if "CC_coords" not in mat_dict:
        raise KeyError("gt.mat 中没有 CC_coords 字段")

    CC = np.array(mat_dict["CC_coords"])

    if CC.shape[0] == num_images and CC.shape[1] == 4:
        return CC, False
    elif CC.shape[0] == 4 and CC.shape[1] == num_images:
        return CC.T, True
    else:
        raise ValueError(
            f"CC_coords 形状异常: {CC.shape}, 与 num_images={num_images} 不匹配"
        )


# =========================================================
# 名称归一化与索引
# =========================================================
def normalize_raw_stem_from_gt_name(name: str) -> str:
    s = str(name).strip()
    s = s.replace("\\", "/").split("/")[-1]
    stem = s.rsplit(".", 1)[0]
    return stem.lower()


def normalize_raw_stem_from_rgbraw_png(png_path: Path) -> str:
    """
    例如: SonyA57_0001.ARW.rgbraw.png -> sonya57_0001
    """
    base = png_path.name
    if base.endswith(RGBRAW_PNG_SUFFIX):
        base = base[:-len(RGBRAW_PNG_SUFFIX)]   # 去掉 .rgbraw.png -> SonyA57_0001.ARW
    base = base.strip()
    stem1 = base.rsplit(".", 1)[0]             # 去掉 .ARW -> SonyA57_0001
    return stem1.lower()


def normalize_raw_stem_from_srgb_path(srgb_path: Path) -> str:
    """
    sRGB 文件名 -> 原始 RAW 名主干
    例如:
      SonyA57_0001.png         -> sonya57_0001
      SonyA57_0001.ARW.png     -> sonya57_0001
    """
    base = srgb_path.name.strip()
    stem1 = base.rsplit(".", 1)[0]             # 去掉外层 .png/.jpg 等
    parts = stem1.rsplit(".", 1)
    if len(parts) == 2 and parts[1].lower() in ("arw", "cr2"):
        stem = parts[0]
    else:
        stem = stem1
    return stem.lower()


def build_name_index(img_names: List[str]) -> Dict[str, int]:
    name_index: Dict[str, int] = {}
    for i, name in enumerate(img_names):
        key = normalize_raw_stem_from_gt_name(name)
        if key not in name_index:
            name_index[key] = i
    return name_index


def build_srgb_index(srgb_dir: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    if not srgb_dir.is_dir():
        print(f"[build_srgb_index] Warning: {srgb_dir} is not a directory, skip.")
        return index

    files: List[Path] = []
    for ext in SRGB_EXTS:
        files.extend(sorted(srgb_dir.glob(f"*{ext}")))

    print(f"[build_srgb_index] {srgb_dir}: found {len(files)} sRGB files.")
    for p in files:
        key = normalize_raw_stem_from_srgb_path(p)
        if key not in index:
            index[key] = p
        else:
            print(f"  [build_srgb_index] Duplicate key for {key}, keep {index[key]}, ignore {p}")
    return index


# =========================================================
# 列出 rgbraw.png
# =========================================================
def list_rgbraw_png_files(png_dir: Path) -> List[Path]:
    if not png_dir.is_dir():
        print(f"[list_rgbraw_png_files] Warning: {png_dir} is not a directory, skip.")
        return []

    files = sorted(png_dir.glob(f"*{RGBRAW_PNG_SUFFIX}"))
    print(f"[list_rgbraw_png_files] {png_dir}: found {len(files)} rgbraw png files.")
    return files


# =========================================================
# 计算裁剪框（anchor×2 + scale×2）
# =========================================================
def compute_crop_box_1based(
    coords_srgb_1based: np.ndarray,
    shape_srgb: Tuple[int, int],
    shape_rgbraw: Tuple[int, int],
    scale_factor: float = 2.0,
    anchor_factor: float = 2.0,
) -> Tuple[int, int, int, int]:
    """
    统一计算裁剪框（内部用 0-based 索引）：

      输入：
        coords_srgb_1based = [r1_s, r2_s, c1_s, c2_s] (NUS, 1-based)
        shape_srgb  = (H_s, W_s)
        shape_rgbraw = (H_r, W_r)
        scale_factor: 高宽放大倍数
        anchor_factor: 锚点放大倍数

      步骤：
        1. 在 sRGB 中计算原始高宽：
             H_cc_s = r2_s - r1_s + 1
             W_cc_s = c2_s - c1_s + 1

        2. 根据 H_r/H_s, W_r/W_s 求基础放大：
             H_scaled_base = H_cc_s * (H_r/H_s)
             W_scaled_base = W_cc_s * (W_r/W_s)

        3. 高宽整体再乘 scale_factor：
             H_scaled = round(H_scaled_base * scale_factor)
             W_scaled = round(W_scaled_base * scale_factor)

        4. 锚点 (r1_s, c1_s) 从 1-based 乘 anchor_factor，再转为 0-based：
             row1_0 = round((r1_s - 1) * anchor_factor)
             col1_0 = round((c1_s - 1) * anchor_factor)

        5. 得到 0-based [row1_0,row2_0), [col1_0,col2_0)
    """
    H_s, W_s = shape_srgb
    H_r, W_r = shape_rgbraw

    r1_s, r2_s, c1_s, c2_s = [int(v) for v in coords_srgb_1based]

    # sRGB 中原始 cc 高宽（1-based）
    H_cc_s = r2_s - r1_s + 1
    W_cc_s = c2_s - c1_s + 1

    # 尺度比
    scale_row = H_r / H_s
    scale_col = W_r / W_s

    # 基础放大
    H_scaled_base = H_cc_s * scale_row
    W_scaled_base = W_cc_s * scale_col

    # 高宽 × scale_factor
    H_scaled = int(round(H_scaled_base * scale_factor))
    W_scaled = int(round(W_scaled_base * scale_factor))

    # 锚点 × anchor_factor，再做 1-based→0-based
    row1_0 = int(round((r1_s - 1) * anchor_factor))
    col1_0 = int(round((c1_s - 1) * anchor_factor))

    # 防越界
    row1_0 = max(row1_0, 0)
    col1_0 = max(col1_0, 0)
    row2_0 = min(row1_0 + H_scaled, H_r)
    col2_0 = min(col1_0 + W_scaled, W_r)

    if row2_0 <= row1_0 or col2_0 <= col1_0:
        raise ValueError(
            f"[compute_crop_box_1based] 无效区域 rows [{row1_0},{row2_0}), "
            f"cols [{col1_0},{col2_0}) (H_r={H_r}, W_r={W_r}, "
            f"H_scaled={H_scaled}, W_scaled={W_scaled})"
        )

    # 打印时用 1-based 方便你肉眼对照
    print(
        f"  [anchor×{anchor_factor}, scale×{scale_factor}] "
        f"row1(1-based)={row1_0+1}, row2(1-based)={row2_0}, "
        f"col1(1-based)={col1_0+1}, col2(1-based)={col2_0}, "
        f"H_scaled={H_scaled}, W_scaled={W_scaled}"
    )

    return row1_0, row2_0, col1_0, col2_0


# =========================================================
# 保存 patch
# =========================================================
def save_cc_patches(
    png_path: Path,
    patch_png: np.ndarray,
    patch_raw: np.ndarray,
):
    """
    保存两个文件：
      - *.rgbraw.png.cc.png ：从 png 扣出的可视化 patch
      - *.rgbraw.png.cc.npy ：从 rgbraw.npy 扣出的真实 RAW RGB 数值
    """

    # 1) RAW RGB patch → npy
    cc_npy_path = png_path.with_suffix(png_path.suffix + ".cc.npy")
    try:
        np.save(cc_npy_path, patch_raw)
        print(f"  [save] CC RAW npy (from rgbraw.npy) saved to: {cc_npy_path}")
    except Exception as e:
        print(f"  [save] Failed to save CC RAW npy: {e}")

    # 2) PNG patch → 可视化
    if patch_png.dtype != np.uint8:
        patch_png_u8 = np.clip(patch_png, 0, 255).astype(np.uint8)
    else:
        patch_png_u8 = patch_png

    cc_png_path = png_path.with_suffix(png_path.suffix + ".cc.png")
    try:
        imageio.imwrite(cc_png_path, patch_png_u8)
        print(f"  [save] CC png (from rgbraw.png) saved to: {cc_png_path}")
    except Exception as e:
        print(f"  [save] Failed to save CC png: {e}")


# =========================================================
# 主流程
# =========================================================
def load_gt_info(mat_path: Path) -> Dict:
    print(f"\n[load_gt_info] Loading: {mat_path}")
    mat_dict = loadmat(mat_path)
    img_names = _parse_all_image_names(mat_dict)
    cc_coords, is_transposed = _parse_cc_coords(mat_dict, len(img_names))
    print(
        f"[load_gt_info] Found {len(img_names)} image names, "
        f"CC_coords shape={cc_coords.shape}, transposed={is_transposed}"
    )
    return {"img_names": img_names, "cc_coords": cc_coords, "mat_dict": mat_dict}


def process_camera_entry(name: str, mat_path: str, png_dir: str, srgb_dir: str):
    print("\n" + "=" * 80)
    print(f"[process_camera_entry] Camera: {name}")
    print(f"  mat_path = {mat_path}")
    print(f"  png_dir  = {png_dir}")
    print(f"  srgb_dir = {srgb_dir}")

    mat_path = Path(mat_path)
    png_dir = Path(png_dir)
    srgb_dir = Path(srgb_dir)

    gt_info = load_gt_info(mat_path)
    img_names = gt_info["img_names"]
    cc_coords_all = gt_info["cc_coords"]

    # all_image_names → index
    name_index = build_name_index(img_names)
    print(f"[process_camera_entry] name_index built with {len(name_index)} entries")

    # sRGB 文件索引
    srgb_index = build_srgb_index(srgb_dir)

    # RGB-RAW PNG 列表
    png_files = list_rgbraw_png_files(png_dir)
    if not png_files:
        print(f"[process_camera_entry] No rgbraw png files in {png_dir}, skip.")
        return

    for png_path in png_files:
        print("-" * 80)
        print(f"[process] RGB-RAW PNG: {png_path}")

        # 从 png 文件名恢复 raw stem
        raw_stem = normalize_raw_stem_from_rgbraw_png(png_path)
        print(f"  normalized raw stem = {raw_stem}")

        # 匹配 gt index
        idx = name_index.get(raw_stem, -1)
        if idx < 0:
            print(f"  [warn] Cannot find matching name in all_image_names for stem='{raw_stem}', skip.")
            continue

        img_name = img_names[idx]
        coords_1b = cc_coords_all[idx]
        print(f"  matched gt index = {idx}, img_name = {img_name}")
        print(f"  CC_coords (1-based, sRGB) = {coords_1b}")

        # 匹配 sRGB
        srgb_path = srgb_index.get(raw_stem, None)
        if srgb_path is None:
            print(f"  [warn] Cannot find sRGB image for stem='{raw_stem}', skip this PNG.")
            continue

        # 读取 sRGB → 只用于确定 H_s, W_s
        try:
            img_srgb = imageio.imread(srgb_path)
        except Exception as e:
            print(f"  [error] Failed to read sRGB image {srgb_path}: {e}")
            continue

        H_s, W_s = img_srgb.shape[:2]

        # 读取 RGB-RAW PNG（可视化）
        try:
            img_rgbraw_png = imageio.imread(png_path)
        except Exception as e:
            print(f"  [error] Failed to read rgbraw PNG: {e}")
            continue

        H_r_png, W_r_png = img_rgbraw_png.shape[:2]

        # 读取 RGB-RAW NPY（真实数值）
        raw_npy_path = png_path.with_suffix(".npy")  # SonyA57_0001.ARW.rgbraw.npy
        if not raw_npy_path.is_file():
            print(f"  [warn] Missing rgbraw npy for {png_path.name}: {raw_npy_path}, skip.")
            continue

        try:
            img_rgbraw_raw = np.load(raw_npy_path)
        except Exception as e:
            print(f"  [error] Failed to load rgbraw npy: {raw_npy_path}, {e}")
            continue

        if img_rgbraw_raw.ndim == 2:
            img_rgbraw_raw = img_rgbraw_raw[..., None]
        if img_rgbraw_raw.ndim != 3:
            print(f"  [warn] rgbraw npy has unexpected shape {img_rgbraw_raw.shape}, skip.")
            continue

        H_r_raw, W_r_raw, _ = img_rgbraw_raw.shape

        # 检查 png 与 npy 是否同尺寸
        if (H_r_png, W_r_png) != (H_r_raw, W_r_raw):
            print(
                f"  [warn] PNG shape {img_rgbraw_png.shape} != NPY shape {img_rgbraw_raw.shape}, "
                f"will use PNG shape for crop, and clamp on RAW."
            )

        print(f"  sRGB shape = ({H_s}, {W_s}), "
              f"RGBRAW PNG shape = ({H_r_png}, {W_r_png}), "
              f"RGBRAW NPY shape = ({H_r_raw}, {W_r_raw})")

        # 计算统一的裁剪框（基于 PNG 的 H_r, W_r）
        try:
            row1_0, row2_0, col1_0, col2_0 = compute_crop_box_1based(
                coords_srgb_1based=coords_1b,
                shape_srgb=(H_s, W_s),
                shape_rgbraw=(H_r_png, W_r_png),
                scale_factor=2.0,
                anchor_factor=2.0,
            )
        except Exception as e:
            print(f"  [error] compute_crop_box failed: {e}")
            continue

        # 在 PNG 上裁剪（用于可视化）
        patch_png = img_rgbraw_png[row1_0:row2_0, col1_0:col2_0]

        # 在 RAW NPY 上裁剪（用于真实数值）
        # 为安全起见，再 clamp 一下索引不超过 RAW 的尺寸
        row2_raw = min(row2_0, H_r_raw)
        col2_raw = min(col2_0, W_r_raw)
        patch_raw = img_rgbraw_raw[row1_0:row2_raw, col1_0:col2_raw, :]

        print(f"  CC patch_png shape = {patch_png.shape}")
        print(f"  CC patch_raw shape = {patch_raw.shape}")

        # 保存
        save_cc_patches(
            png_path=png_path,
            patch_png=patch_png,
            patch_raw=patch_raw,
        )


def main():
    for cfg in CAMERA_CONFIGS:
        process_camera_entry(
            name=cfg["name"],
            mat_path=cfg["mat_path"],
            png_dir=cfg["png_dir"],
            srgb_dir=cfg["srgb_dir"],
        )


if __name__ == "__main__":
    main()
