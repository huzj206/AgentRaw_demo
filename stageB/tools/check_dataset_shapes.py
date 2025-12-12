#!/usr/bin/env python
import os
import numpy as np
from pathlib import Path

def main():
    xyz_dir = Path("/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/xyz_train")
    rawrgb_dir = Path("/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/rawrgb_train")

    xyz_files = sorted(xyz_dir.glob("*.npy"))
    rawrgb_files = sorted(rawrgb_dir.glob("*_full.npy"))

    print(f"Found {len(xyz_files)} XYZ files")
    print(f"Found {len(rawrgb_files)} RAW-RGB full files\n")

    # 建立字典方便配对
    xyz_map = {f.stem: f for f in xyz_files}
    rawrgb_map = {f.stem.replace("_full", ""): f for f in rawrgb_files}

    missing_xyz = []
    missing_rawrgb = []

    # 统一收集 shape
    shape_stats = {}

    # 检查配对
    for stem in sorted(set(list(xyz_map.keys()) + list(rawrgb_map.keys()))):
        xyz_path = xyz_map.get(stem, None)
        rawrgb_path = rawrgb_map.get(stem, None)

        if xyz_path is None:
            missing_xyz.append(stem)
            continue
        if rawrgb_path is None:
            missing_rawrgb.append(stem)
            continue

        # 加载 shape
        xyz = np.load(xyz_path)
        rawrgb = np.load(rawrgb_path)

        xyz_shape = xyz.shape  # (H, W, 3) 或 (3, H, W)?
        raw_shape = rawrgb.shape

        # 保证 shape 用统一格式展示
        shape_stats.setdefault(str(xyz_shape), 0)
        shape_stats[str(xyz_shape)] += 1

        print(f"[OK] {stem}: XYZ={xyz_shape}, RAW-RGB={raw_shape}")

        if xyz_shape != raw_shape:
            print(f"  [MISMATCH] Shape mismatch for {stem}: XYZ={xyz_shape}, RAW-RGB={raw_shape}")

    print("\n================== SUMMARY ==================")
    print("Unique shapes found:")
    for shape, count in shape_stats.items():
        print(f"  {shape}: {count} files")

    if len(missing_xyz) > 0:
        print("\nMissing XYZ for:")
        for s in missing_xyz:
            print(" ", s)

    if len(missing_rawrgb) > 0:
        print("\nMissing RAW-RGB for:")
        for s in missing_rawrgb:
            print(" ", s)

    print("\nDone.")

if __name__ == "__main__":
    main()
