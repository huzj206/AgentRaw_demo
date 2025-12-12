#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
对单张 Nikon FiveK RAW 做 simple demosaic + exiftool 白平衡 + ForwardMatrix1 色彩变换 +
以及标准 RAW→XYZ（基于 ColorMatrix1/2 + 色温插值）的流程 + 可视化：

流程：
1) rawpy 读取 DNG，拿到 Bayer RAW (H, W)
2) simple demosaic（按 2x2 block）：
      R = R 像素
      B = B 像素
      G = (G1 + G2) / 2
   得到 RAW RGB (H/2, W/2, 3)

3) exiftool 读取 AsShotNeutral -> 计算 WB 增益 (gain_R, gain_G, gain_B)
   对 RAW RGB 做白平衡 -> RAW RGB WB

4) exiftool 读取 ForwardMatrix1 (3x3)，对白平衡后的 RGB 做线性色彩变换：
      rgb_cm = rgb_wb @ M^T

5) 新增：RAW→XYZ 分支
   - exiftool 读取 ColorMatrix1/2 (3x3)
   - exiftool 读取 XMP:ColorTemperature（例如 5800K）
   - 以 Standard Light A (~2850K) 与 D65 (~6500K) 为端点做线性插值：
         CM = (1-w)*CM1 + w*CM2
     其中 w = (T - 2850) / (6500 - 2850)，并截断到 [0,1]
   - 使用 CM 进行 cameraRGB_after_WB → XYZ：
         xyz = rgb_wb @ CM^T
   - 打印 XYZ 左上角 4x4
   - 保存：
         <stem>.xyz_cm_interp.npy
         <stem>_xyz_cm_interp_vis.png    （简单当作 3 通道图看一眼）
"""

import pathlib
import subprocess
import re

import rawpy
import numpy as np
import imageio.v2 as imageio


# 固定读取这张 RAW
RAW_PATH = pathlib.Path(
    "/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/raw_test3/a0312-_DSC5579.dng"
)

# Nikon D700：根据你前面打印的 min/max
BLACK_LEVEL = 23.0
WHITE_LEVEL = 16383.0


def simple_block_demosaic(bayer: np.ndarray, raw_pattern, color_desc: bytes) -> np.ndarray:
    """根据 raw_pattern (2x2) 和 color_desc (例如 b'RGBG') 做最简单 2x2 block demosaic。"""
    H, W = bayer.shape
    # 保证是偶数尺寸
    H2 = H // 2 * 2
    W2 = W // 2 * 2
    bayer = bayer[:H2, :W2]

    offsets_R = None
    offsets_B = None
    offsets_G = []

    for dy in range(2):
        for dx in range(2):
            ch_idx = raw_pattern[dy, dx]
            ch_char = chr(color_desc[ch_idx])  # 'R' / 'G' / 'B'

            if ch_char == 'R':
                offsets_R = (dy, dx)
            elif ch_char == 'B':
                offsets_B = (dy, dx)
            elif ch_char == 'G':
                offsets_G.append((dy, dx))

    if offsets_R is None or offsets_B is None or len(offsets_G) != 2:
        raise ValueError(
            f"Unexpected CFA pattern: raw_pattern={raw_pattern}, color_desc={color_desc}"
        )

    dyR, dxR = offsets_R
    dyB, dxB = offsets_B
    (dyG1, dxG1), (dyG2, dxG2) = offsets_G

    # 每隔 2 像素采样一次，得到 H/2 x W/2
    R = bayer[dyR::2, dxR::2].astype(np.float32)
    B = bayer[dyB::2, dxB::2].astype(np.float32)
    G1 = bayer[dyG1::2, dxG1::2].astype(np.float32)
    G2 = bayer[dyG2::2, dxG2::2].astype(np.float32)
    G = 0.5 * (G1 + G2)

    H_out, W_out = R.shape
    rgb = np.zeros((H_out, W_out, 3), dtype=np.float32)
    rgb[..., 0] = R
    rgb[..., 1] = G
    rgb[..., 2] = B

    return rgb


def visualize_rawrgb(rgb_raw: np.ndarray, out_png: pathlib.Path):
    """将 3 通道数据做简单归一化 + gamma，然后保存为 PNG。"""
    rgb_norm = (rgb_raw - BLACK_LEVEL) / (WHITE_LEVEL - BLACK_LEVEL)
    rgb_norm = np.clip(rgb_norm, 0.0, 1.0)

    rgb_gamma = np.clip(rgb_norm ** (1 / 2.2), 0.0, 1.0)
    rgb_u8 = (rgb_gamma * 255.0).astype(np.uint8)

    imageio.imwrite(out_png, rgb_u8)
    print(f"[OK] 保存 PNG: {out_png}")


def run_exiftool_single_tag(raw_path: pathlib.Path, tag: str):
    """调用 exiftool 读取单个 tag（如 -AsShotNeutral），返回 stdout 字符串（去掉首尾空白）。"""
    cmd = ["exiftool", f"-{tag}", "-s", "-s", "-s", str(raw_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[WARN] exiftool 调用 {tag} 失败：", result.stderr.strip())
        return None
    out = result.stdout.strip()
    if not out:
        print(f"[WARN] exiftool 没有返回 {tag}，stdout 为空")
        return None
    return out


def parse_floats_from_line(line: str, expected_min: int = 0):
    """从一行字符串中解析浮点数，返回 list[float]，若数量不足 expected_min 则返回 None。"""
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)
    if expected_min and len(nums) < expected_min:
        print(f"[WARN] 解析数字数量不足（期望至少 {expected_min} 个）：{line}")
        return None
    try:
        return [float(x) for x in nums]
    except ValueError:
        print(f"[WARN] 转换浮点数失败：{line}")
        return None


def read_as_shot_neutral(raw_path: pathlib.Path):
    """使用 exiftool 读取 AsShotNeutral，返回 numpy 数组 [Nr, Ng, Nb] (float32)。"""
    line = run_exiftool_single_tag(raw_path, "AsShotNeutral")
    if line is None:
        return None
    vals = parse_floats_from_line(line, expected_min=3)
    if vals is None:
        return None
    return np.array(vals[:3], dtype=np.float32)


def compute_wb_gains_from_neutral(neutral: np.ndarray):
    """由 AsShotNeutral (Nr, Ng, Nb) 计算白平衡增益 (gain_R, gain_G, gain_B)。"""
    neutral = np.clip(neutral, 1e-6, None)
    gains = neutral[1] / neutral  # 以 G 通道为 1
    return gains  # [gain_R, gain_G, gain_B]


def read_forward_matrix1(raw_path: pathlib.Path):
    """使用 exiftool 读取 ForwardMatrix1，解析成 3x3 矩阵 (float32)。"""
    line = run_exiftool_single_tag(raw_path, "ForwardMatrix1")
    if line is None:
        return None
    vals = parse_floats_from_line(line, expected_min=9)
    if vals is None or len(vals) < 9:
        return None
    M = np.array(vals[:9], dtype=np.float32).reshape(3, 3)
    return M


def read_color_matrix(raw_path: pathlib.Path, idx: int):
    """
    读取 ColorMatrix1 或 ColorMatrix2（idx=1/2），解析成 3x3 矩阵 (float32)。
    """
    assert idx in (1, 2)
    tag = f"ColorMatrix{idx}"
    line = run_exiftool_single_tag(raw_path, tag)
    if line is None:
        return None
    vals = parse_floats_from_line(line, expected_min=9)
    if vals is None or len(vals) < 9:
        return None
    M = np.array(vals[:9], dtype=np.float32).reshape(3, 3)
    return M


def read_xmp_color_temperature(raw_path: pathlib.Path):
    """
    读取 XMP:ColorTemperature，返回 float（色温 K），若不存在则返回 None。
    """
    cmd = ["exiftool", "-XMP:ColorTemperature", "-s", "-s", "-s", str(raw_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("[WARN] exiftool 调用 XMP:ColorTemperature 失败：", result.stderr.strip())
        return None
    line = result.stdout.strip()
    if not line:
        print("[WARN] 文件中没有 XMP:ColorTemperature 字段")
        return None
    vals = parse_floats_from_line(line, expected_min=1)
    if vals is None or not vals:
        return None
    return float(vals[0])


def main():
    print(f"[INFO] 读取 RAW: {RAW_PATH}")
    stem = RAW_PATH.stem  # a0312-_DSC5579
    out_npy = pathlib.Path(f"{stem}.rawrgb.npy")
    out_npy_wb = pathlib.Path(f"{stem}.rawrgb_wb.npy")
    out_npy_cm = pathlib.Path(f"{stem}.rawrgb_cm.npy")
    out_png_cm = pathlib.Path(f"{stem}_rawrgb_cm_vis.png")

    # 新增：XYZ 插值路径输出
    out_xyz_cm = pathlib.Path(f"{stem}.xyz_cm_interp.npy")
    out_png_xyz_cm = pathlib.Path(f"{stem}_xyz_cm_interp_vis.png")

    # 1) 读取 Bayer RAW
    with rawpy.imread(str(RAW_PATH)) as raw:
        if raw.raw_image_visible is not None:
            bayer = raw.raw_image_visible.copy()
        else:
            bayer = raw.raw_image.copy()

        raw_pattern = raw.raw_pattern
        color_desc = raw.color_desc

    print(f"[INFO] Bayer shape = {bayer.shape}, dtype = {bayer.dtype}")
    print("raw_pattern =")
    print(raw_pattern)
    print("color_desc =", color_desc)

    # 打印 Bayer RAW 左上角 4x4
    print("\n[DEBUG] Bayer RAW 左上角 4x4 像素：")
    patch = bayer[:4, :4]
    for row in patch:
        print("    " + "  ".join(f"{int(v):5d}" for v in row))

    # 2) simple demosaic -> RAW RGB
    rgb = simple_block_demosaic(bayer, raw_pattern, color_desc)
    print(f"\n[INFO] RAW RGB shape = {rgb.shape}, dtype = {rgb.dtype}")

    np.save(out_npy, rgb)
    print(f"[OK] 保存 RAW RGB .npy: {out_npy}")

    print("\n[DEBUG] RAW RGB (未白平衡) 左上角 2x2 像素 (R, G, B)：")
    for y in range(2):
        for x in range(2):
            r, g, b = rgb[y, x]
            print(f"({y},{x}): R={r:.1f}, G={g:.1f}, B={b:.1f}")
        print()

    # 3) AsShotNeutral -> WB 增益
    neutral = read_as_shot_neutral(RAW_PATH)
    if neutral is None:
        print("[WARN] 无法获取 AsShotNeutral，跳过白平衡，增益设为 1。")
        rgb_wb = rgb.copy()
        gains = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    else:
        print(f"[INFO] AsShotNeutral = {neutral.tolist()}")
        gains = compute_wb_gains_from_neutral(neutral)
        print(f"[INFO] 计算得到 WB 增益 (R, G, B) = {gains.tolist()}")

        rgb_wb = rgb.copy()
        rgb_wb[..., 0] *= gains[0]
        rgb_wb[..., 1] *= gains[1]
        rgb_wb[..., 2] *= gains[2]

    np.save(out_npy_wb, rgb_wb)
    print(f"[OK] 保存 白平衡后 RAW RGB .npy: {out_npy_wb}")

    print("\n[DEBUG] RAW RGB (白平衡后) 左上角 2x2 像素 (R, G, B)：")
    for y in range(2):
        for x in range(2):
            r, g, b = rgb_wb[y, x]
            print(f"({y},{x}): R={r:.1f}, G={g:.1f}, B={b:.1f}")
        print()

    # 4) ForwardMatrix1 色彩矩阵变换（原有分支）
    M_fwd = read_forward_matrix1(RAW_PATH)
    if M_fwd is None:
        print("[WARN] 无法获取 ForwardMatrix1，跳过色彩矩阵变换。")
        rgb_cm = rgb_wb.copy()
    else:
        print(f"[INFO] ForwardMatrix1 =\n{M_fwd}")
        rgb_cm = np.tensordot(rgb_wb, M_fwd.T, axes=1)

    np.save(out_npy_cm, rgb_cm)
    print(f"[OK] 保存 色彩矩阵后 RAW RGB .npy: {out_npy_cm}")

    print("\n[DEBUG] RAW RGB (ForwardMatrix1 后) 左上角 4x4 像素 (R, G, B)：")
    H_cm, W_cm, _ = rgb_cm.shape
    h_patch = min(4, H_cm)
    w_patch = min(4, W_cm)
    for y in range(h_patch):
        row_str = []
        for x in range(w_patch):
            r, g, b = rgb_cm[y, x]
            row_str.append(f"({r:.1f},{g:.1f},{b:.1f})")
        print("    " + "  ".join(row_str))

    # 5) 用 ForwardMatrix1 后的 RGB 可视化
    visualize_rawrgb(rgb_cm, out_png_cm)

    # ======================================================================
    # 6) 新增：标准 RAW→XYZ 分支（基于 ColorMatrix1/2 + 色温插值）
    # ======================================================================
    print("\n===== RAW → demosaic → WB → ColorMatrix1/2 插值 → XYZ 分支 =====")

    # 6.1 读取 ColorMatrix1 / ColorMatrix2
    CM1 = read_color_matrix(RAW_PATH, 1)
    CM2 = read_color_matrix(RAW_PATH, 2)
    if CM1 is None or CM2 is None:
        print("[WARN] 未能同时获取 ColorMatrix1 和 ColorMatrix2，跳过 XYZ 分支。")
        return

    print("[INFO] ColorMatrix1 =\n", CM1)
    print("[INFO] ColorMatrix2 =\n", CM2)

    # 6.2 读取 XMP:ColorTemperature（例如 5800K）
    T = read_xmp_color_temperature(RAW_PATH)
    if T is None:
        print("[WARN] 无法获取 XMP:ColorTemperature，假设 T=5800K。")
        T = 5800.0
    print(f"[INFO] XMP ColorTemperature = {T:.1f} K")

    # 6.3 以 Standard Light A (~2850K) 与 D65 (~6500K) 为端点线性插值
    T1 = 2850.0
    T2 = 6500.0
    w = (T - T1) / (T2 - T1)
    w = float(np.clip(w, 0.0, 1.0))
    print(f"[INFO] 以 T1={T1:.0f}K (StdA), T2={T2:.0f}K (D65) 插值，w = {w:.4f}")

    CM_interp = (1.0 - w) * CM1 + w * CM2
    print("[INFO] 插值得到 ColorMatrix(T) = (1-w)*CM1 + w*CM2 ：\n", CM_interp)

    # 6.4 cameraRGB_after_WB → XYZ （线性）
    xyz = np.tensordot(rgb_wb, CM_interp.T, axes=1)  # (H,W,3)
    np.save(out_xyz_cm, xyz)
    print(f"[OK] 保存 XYZ (CM 插值后) .npy: {out_xyz_cm}")

    print("\n[DEBUG] XYZ (CM 插值后) 左上角 4x4 像素 (X, Y, Z)：")
    H_xyz, W_xyz, _ = xyz.shape
    h_patch = min(4, H_xyz)
    w_patch = min(4, W_xyz)
    for y in range(h_patch):
        row_str = []
        for x in range(w_patch):
            Xv, Yv, Zv = xyz[y, x]
            row_str.append(f"({Xv:.1f},{Yv:.1f},{Zv:.1f})")
        print("    " + "  ".join(row_str))

    # 6.5 用 XYZ 直接可视化（简单当作 3 通道数值看一眼）
    visualize_rawrgb(xyz, out_png_xyz_cm)


if __name__ == "__main__":
    main()
