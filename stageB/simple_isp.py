#!/usr/bin/env python
"""
A very simple ISP for packed 4-channel RGGB RAW:

Input:
    raw4: np.ndarray, shape (H, W, 4), float32 or float64
          channels = [R, G1, G2, B]

Steps:
    1) Normalize by black/white level
    2) Convert to RAW-RGB: R, G=(G1+G2)/2, B
    3) Apply per-channel white balance
    4) Gamma correction -> sRGB [0,1]
"""

from __future__ import annotations
import numpy as np


def _to_array(x, ch=4):
    """helper: scalar or iterable -> np.array with shape (ch,)"""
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
    wb_gains=(1.0, 1.0, 1.0),
    gamma: float = 2.2,
    clip: bool = True,
) -> np.ndarray:
    """
    Args:
        raw4: (H, W, 4) packed RGGB, channels = [R, G1, G2, B].
              可以是 [0,1] 范围，也可以是 sensor DN（配合 black/white 使用）
        black_level: 标量或 4 元数组，对应每个通道的黑电平
        white_level: 标量或 4 元数组，对应每个通道的白电平
        wb_gains: (wr, wg, wb)，对 demosaic 之后的 RGB 做简单白平衡
        gamma: gamma 校正指数，典型 2.2
        clip: 是否在每一步后裁剪到 [0,1]

    Returns:
        srgb: (H, W, 3) float32, in [0,1]
    """
    if raw4.ndim != 3 or raw4.shape[2] != 4:
        raise ValueError(f"simple_ISP expects (H,W,4), got {raw4.shape}")

    raw = raw4.astype(np.float32)

    # ---- 1) 黑白电平归一化 ----
    bl = _to_array(black_level, ch=4).reshape(1, 1, 4)
    wl = _to_array(white_level, ch=4).reshape(1, 1, 4)
    denom = np.maximum(wl - bl, 1e-6)

    raw_norm = (raw - bl) / denom
    if clip:
        raw_norm = np.clip(raw_norm, 0.0, 1.0)

    # ---- 2) packed RGGB -> RAW-RGB ----
    # 你的训练前处理：R = R, G = (G1+G2)/2, B = B
    R = raw_norm[..., 0]
    G1 = raw_norm[..., 1]
    G2 = raw_norm[..., 2]
    B = raw_norm[..., 3]

    G = 0.5 * (G1 + G2)

    # ---- 3) 白平衡 ----
    wr, wg, wb = wb_gains
    R_wb = R * float(wr)
    G_wb = G * float(wg)
    B_wb = B * float(wb)

    rgb = np.stack([R_wb, G_wb, B_wb], axis=-1)
    if clip:
        rgb = np.clip(rgb, 0.0, 1.0)

    # ---- 4) gamma 矫正 ----
    if gamma is not None and gamma > 0:
        rgb = np.clip(rgb, 0.0, 1.0)
        rgb = np.power(rgb, 1.0 / float(gamma))

    if clip:
        rgb = np.clip(rgb, 0.0, 1.0)

    return rgb.astype(np.float32)
