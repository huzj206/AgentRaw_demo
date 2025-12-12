#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import subprocess
import json
import glob

# 你给的路径
ROOT = "/data/umihebi0/users/z-hu/AgentRAW/CCMNet/raw_nus3_sony"

# 允许的文件后缀（你可以根据需要扩展）
EXTS = [".dng", ".DNG", ".arw", ".ARW", ".tif", ".TIF", ".jpg", ".JPG", ".png", ".PNG"]

def is_raw_file(fname):
    return any(fname.endswith(ext) for ext in EXTS)

def read_exif(path):
    """
    调用 exiftool 并解析 JSON 输出
    """
    try:
        result = subprocess.run(
            ["exiftool", "-json", path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        if result.returncode != 0:
            print(f"[ERROR] exiftool 解析失败: {path}")
            print(result.stderr)
            return None

        data = json.loads(result.stdout)
        if isinstance(data, list) and len(data) > 0:
            return data[0]
        return data

    except Exception as e:
        print(f"[EXCEPTION] {path}: {e}")
        return None


def main():
    files = []
    for ext in EXTS:
        files.extend(glob.glob(os.path.join(ROOT, f"*{ext}")))

    files = sorted(files)

    if not files:
        print(f"路径下没有找到 RAW / 图像文件: {ROOT}")
        return

    print(f"共找到 {len(files)} 个文件，将读取 EXIF 信息...\n")

    for idx, f in enumerate(files, 1):
        print("=" * 80)
        print(f"[{idx}/{len(files)}] 文件: {f}")
        print("-" * 80)

        exif = read_exif(f)
        if exif is None:
            continue

        # 打印几个你常用的关键字段，如果没有会自动跳过
        keys_of_interest = [
            "Make",
            "Model",
            "LensModel",
            "CreateDate",
            "ExposureTime",
            "FNumber",
            "ISO",
            "FocalLength",
            "WhiteBalance",
            "ColorMatrix1",
            "ColorMatrix2",
            "BlackLevel",
            "BlackLevelPattern",
            "DNGVersion",
        ]

        for k in keys_of_interest:
            if k in exif:
                print(f"{k}: {exif[k]}")

        # 想看完整 EXIF 就把这一行取消注释
        # print(json.dumps(exif, indent=4))

        print("\n")

if __name__ == "__main__":
    main()
