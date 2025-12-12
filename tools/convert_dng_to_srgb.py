#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import glob
import rawpy
import imageio.v2 as imageio


RAW_DIR_DEFAULT = "/data/umihebi0/users/z-hu/AgentRAW/CCMNet/raw_nus3"
RGB_DIR_DEFAULT = "/data/umihebi0/users/z-hu/AgentRAW/CCMNet/sRGB_nus"


def convert_raw_to_srgb(raw_path, out_path):
    """
    读取单张 RAW (.dng / .arw)，使用 rawpy 转成 sRGB，并保存为 8-bit PNG
    """
    with rawpy.imread(raw_path) as raw:
        rgb = raw.postprocess(
            use_camera_wb=True,                      # 使用相机白平衡
            no_auto_bright=True,                     # 关闭自动增亮
            output_bps=8,                            # 输出 8-bit
            output_color=rawpy.ColorSpace.sRGB,      # sRGB
            gamma=(2.222, 4.5),
            demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
        )

    imageio.imwrite(out_path, rgb)


def main(
    raw_dir=RAW_DIR_DEFAULT,
    rgb_dir=RGB_DIR_DEFAULT,
):
    os.makedirs(rgb_dir, exist_ok=True)

    # ⭐ 支持 DNG 和 ARW
    RAW_EXTS = ["*.dng", "*.DNG", "*.arw", "*.ARW"]

    raw_files = []
    for ext in RAW_EXTS:
        raw_files.extend(glob.glob(os.path.join(raw_dir, ext)))

    raw_files = sorted(raw_files)

    if not raw_files:
        print(f"在目录中没有找到 RAW 文件（dng/arw）：{raw_dir}")
        return

    print(f"发现 {len(raw_files)} 个 RAW 文件，开始转换...")
    print(f"输入目录: {raw_dir}")
    print(f"输出目录: {rgb_dir}")

    for idx, raw_path in enumerate(raw_files, 1):
        basename = os.path.splitext(os.path.basename(raw_path))[0]
        out_path = os.path.join(rgb_dir, f"{basename}.png")

        if os.path.exists(out_path):
            print(f"[{idx}/{len(raw_files)}] 跳过（已存在）：{out_path}")
            continue

        print(f"[{idx}/{len(raw_files)}] 处理：{raw_path}")
        try:
            convert_raw_to_srgb(raw_path, out_path)
        except Exception as e:
            print(f"  -> 转换失败：{e}")
        else:
            print(f"  -> 已保存：{out_path}")


if __name__ == "__main__":
    main()
