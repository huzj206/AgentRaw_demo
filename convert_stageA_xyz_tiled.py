#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage A Inference (TILED): sRGB -> CIE XYZ

- 始终使用带 overlap 的滑窗 + 融合（不再做整图前向）
- 使用你已经修改好的 ReRAW（out_size=3 + no downsample）
- 使用 StageA 的 cfg.py 和 best.pth
- 输入: sRGB 图像 (png/jpg/npy)，H×W×3, uint8 或 float32
- 输出: 预测的 XYZ .npy (float32, H×W×3, 约在 [0,1])

用法示例：
    python convert_stageA_xyz_tiled.py \
        -g 0 \
        -f ./outputs/1764840231 \
        -i /data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/sRGB_test3 \
        -o ./result/converted_stageA_test3_nikon_org
"""

import os
import argparse

import cv2
import numpy as np
import torch
from tqdm import tqdm

from resources.models import ReRAW
from resources.utils import load_cfg


# ------------------------------
# 生成融合权重：边缘衰减，中间权重高
# ------------------------------
def make_blend_weight(h, w, overlap):
    """
    生成一个 h×w 的平滑权重矩阵：
    - 中心权重为 1
    - 边缘在 overlap 像素内线性衰减到 0
    """
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)

    if overlap > 0:
        oh = min(overlap, h // 2)
        ow = min(overlap, w // 2)

        if oh > 0:
            ramp_y = np.linspace(0.0, 1.0, oh, dtype=np.float32)
            wy[:oh] = ramp_y          # 顶部：0 -> 1
            wy[-oh:] = ramp_y[::-1]   # 底部：1 -> 0

        if ow > 0:
            ramp_x = np.linspace(0.0, 1.0, ow, dtype=np.float32)
            wx[:ow] = ramp_x          # 左侧：0 -> 1
            wx[-ow:] = ramp_x[::-1]   # 右侧：1 -> 0

    weight = wy[:, None] * wx[None, :]   # (h, w)
    return weight


# ------------------------------
# 带 overlap 的滑窗 + 融合（唯一入口）
# ------------------------------
def convert_image_xyz_tiled(
    model,
    img_rgb,
    context_size=(128, 128),
    scale_back=1.0,
    tile_size=1024,
    overlap=64,
):
    """
    带 overlap 的滑窗 + 融合版本（所有图片都走这个函数）

    Args:
        model:       ReRAW(in_size=3, out_size=3)，已 .eval() 且在 CUDA 上
        img_rgb:     H×W×3, float32, 已经 /256 归一化
        context_size: GlobalContextModule 用的整图 context 尺寸
        scale_back:  dataset['rggb_max']，还原回 [0,1] 域
        tile_size:   滑窗 tile 的最大尺寸（正方形）
        overlap:     邻接 tile 的重叠宽度（像素）

    Returns:
        out_xyz: H×W×3, float32, 约在 [0,1]
    """
    model.eval()
    img_h, img_w = img_rgb.shape[:2]

    assert tile_size > 2 * overlap, "tile_size 必须大于 2 * overlap，否则步长会 <= 0"

    print(f"[INFO] tiled inference: H={img_h}, W={img_w}, tile_size={tile_size}, overlap={overlap}")

    # 全图 context（只算一次）
    context = cv2.resize(img_rgb, context_size, interpolation=cv2.INTER_AREA)
    g = context.transpose(2, 0, 1)[None, ...]          # (1,3,Hc,Wc)
    g_t = torch.from_numpy(g).cuda(non_blocking=True)

    # 输出累加器 + 权重累加器
    out_accum = np.zeros((img_h, img_w, 3), dtype=np.float32)
    weight_accum = np.zeros((img_h, img_w, 1), dtype=np.float32)

    # 滑窗步长 = tile_size - 2 * overlap
    step_y = tile_size - 2 * overlap
    step_x = tile_size - 2 * overlap

    if step_y <= 0 or step_x <= 0:
        raise ValueError("tile_size 和 overlap 设置不合理，导致步长 <= 0")

    # 遍历所有 tile
    for y0 in range(0, img_h, step_y):
        y1 = min(y0 + tile_size, img_h)

        for x0 in range(0, img_w, step_x):
            x1 = min(x0 + tile_size, img_w)

            tile = img_rgb[y0:y1, x0:x1, :]            # (th, tw, 3)
            th, tw = tile.shape[:2]

            # 当前 tile 的融合权重
            weight = make_blend_weight(th, tw, overlap)  # (th, tw)
            weight_3 = weight[:, :, None]                # (th, tw, 1)

            # HWC -> NCHW
            x_tile = tile.transpose(2, 0, 1)[None, ...]   # (1,3,th,tw)
            x_t = torch.from_numpy(x_tile).cuda(non_blocking=True)

            with torch.no_grad():
                y_tile, _, _ = model(x_t, g_t)            # (1,3,th,tw)

            y_np = y_tile[0].detach().cpu().numpy().transpose(1, 2, 0)  # (th, tw, 3)
            y_np = np.clip(y_np * scale_back, 0.0, 1.0)

            # 加权累加
            out_accum[y0:y1, x0:x1, :] += y_np * weight_3
            weight_accum[y0:y1, x0:x1, :] += weight_3

    # 归一化：像素点除以总权重
    eps = 1e-6
    out_xyz = out_accum / (weight_accum + eps)

    out_xyz = np.clip(out_xyz, 0.0, 1.0).astype(np.float32)
    return out_xyz


# ------------------------------
# 单张图像推理
# ------------------------------
def run_stageA_xyz_single(
    model,
    file_name,
    input_path,
    output_path,
    cfg_sample,
    cfg_train,
    dataset,
    cuda_no,
):
    file_stem, ext = os.path.splitext(file_name)
    ext = ext.lstrip(".")

    input_file_path = os.path.join(input_path, file_name)

    # 读 sRGB
    if ext == "npy":
        original_rgb = np.load(input_file_path).astype(np.float32)
    elif ext in ["JPG", "JPEG", "jpg", "jpeg", "png", "PNG"]:
        original_rgb = cv2.imread(input_file_path)
        if original_rgb is None:
            print(f"[WARN] 读取失败，跳过: {input_file_path}")
            return
        original_rgb = cv2.cvtColor(original_rgb, cv2.COLOR_BGR2RGB).astype(
            np.float32
        )
    else:
        print(f"[WARN] unsupported extension: {file_name}, skip.")
        return

    # 按训练时的方式归一化：/256
    original_rgb = original_rgb / 256.0

    # 从 cfg_sample 读取 context_size，没有就给默认值
    context_size = cfg_sample.get("context_size", (128, 128))
    rggb_max = dataset.get("rggb_max", 1.0)

    img_h, img_w = original_rgb.shape[:2]
    print(f"[INFO] process {file_name}: H={img_h}, W={img_w}")

    # 这里**无条件**走 tiled 版本（不再调用整图版本）
    pred_xyz = convert_image_xyz_tiled(
        model,
        original_rgb,
        context_size=context_size,
        scale_back=rggb_max,
        tile_size=256,   # 你可以改成 128 / 64 再试，小 tile 更安全
        overlap=32,
    )

    # 保存 .npy (H,W,3)，float32
    save_xyz_path = os.path.join(output_path, file_stem + "_pred_xyz.npy")
    np.save(save_xyz_path, pred_xyz)


# ------------------------------
# main
# ------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stage A (sRGB -> CIE XYZ) tiled conversion with overlap."
    )
    parser.add_argument(
        "-g", "--gpu", type=int, default=0, help="GPU id used to convert the images."
    )
    parser.add_argument(
        "-f", "--folder", type=str, default="", help="Checkpoint folder (with best.pth + cfg.py)"
    )
    parser.add_argument(
        "-i", "--input_path", type=str, default="", help="Input folder with sRGB images"
    )
    parser.add_argument(
        "-o", "--output_path", type=str, default="", help="Output folder for XYZ .npy"
    )
    args = parser.parse_args()

    cuda_no = str(args.gpu)
    device = torch.device(f"cuda:{cuda_no}")
    torch.cuda.set_device(device)

    checkpoint_folder = args.folder
    input_path = args.input_path
    output_path = args.output_path
    os.makedirs(output_path, exist_ok=True)

    # 从训练 workspace 里加载 cfg
    cfg_path = os.path.join(checkpoint_folder, "cfg.py")
    model_path = os.path.join(checkpoint_folder, "best.pth")

    dataset, cfg_sample, cfg_train = load_cfg(cfg_path)

    # 构建模型（单模型，无多进程）
    model = ReRAW(
        in_size=3,
        out_size=3,
        target_size=cfg_train["target_size"],
        hidden_size=cfg_train["hidden_size"],
        n_layers=cfg_train["depth"],
        gammas=cfg_train["gammas"],
    )
    state_dict = torch.load(model_path, map_location=f"cuda:{cuda_no}")
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # 输入文件列表
    input_files = [
        f
        for f in os.listdir(input_path)
        if os.path.isfile(os.path.join(input_path, f))
    ]
    input_files.sort()

    print(f"Found {len(input_files)} input images in {input_path}")

    # 单进程顺序跑，便于 debug，也避免 multiprocessing + CUDA 的各种坑
    for file_name in tqdm(input_files, desc="StageA sRGB->XYZ (tiled)"):
        run_stageA_xyz_single(
            model,
            file_name,
            input_path,
            output_path,
            cfg_sample,
            cfg_train,
            dataset,
            args.gpu,
        )
