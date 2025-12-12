#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import shutil
from pathlib import Path

# ---------------------------------------------------
# 路径配置
# ---------------------------------------------------
RAW_DIR = Path("/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/raw")
SRGB_DIR = Path("/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/sRGB")
META_JSON = Path("/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/Canon_EOS_5D.json")

OUT_META_RAW = Path("/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/meta_raw")
OUT_META_SRGB = Path("/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/meta_sRGB")

OUT_UNKNOWN_RAW = Path("/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/unknown_raw")
OUT_UNKNOWN_SRGB = Path("/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/unknown_sRGB")

# known 类别
KNOWN_LIGHT = {"artificial", "mixed", "sun_sky"}
KNOWN_LOCATION = {"indoor", "outdoor"}


def ensure_dir(d):
    d.mkdir(parents=True, exist_ok=True)


def extract_stem(fname: str):
    """从 JSON key（例如 xxx.dng）取 stem"""
    return Path(fname).stem


def main():
    print("==== 提取 known / unknown metadata 样本 ====")

    ensure_dir(OUT_META_RAW)
    ensure_dir(OUT_META_SRGB)
    ensure_dir(OUT_UNKNOWN_RAW)
    ensure_dir(OUT_UNKNOWN_SRGB)

    # ------------------------------
    # 加载 JSON
    # ------------------------------
    with open(META_JSON, "r") as f:
        meta = json.load(f)

    print(f"JSON entries = {len(meta)}")

    known_stems = []
    unknown_stems = []

    # ------------------------------
    # 遍历 JSON 判断 known vs unknown
    # ------------------------------
    for fname, info in meta.items():
        stem = extract_stem(fname)
        cats = info.get("categories", {})

        light = str(cats.get("light", "unknown"))
        loc = str(cats.get("location", "unknown"))

        if (light in KNOWN_LIGHT) and (loc in KNOWN_LOCATION):
            known_stems.append(stem)
        else:
            unknown_stems.append(stem)

    known_stems = sorted(set(known_stems))
    unknown_stems = sorted(set(unknown_stems))

    print(f"Known stems = {len(known_stems)}")
    print(f"Unknown stems = {len(unknown_stems)}")

    # ------------------------------
    # 定义一个复制函数
    # ------------------------------
    def copy_by_stems(stems, out_raw_dir, out_srgb_dir):
        copied = 0
        missing_raw = 0
        missing_srgb = 0

        for stem in stems:
            raw_files = list(RAW_DIR.glob(f"{stem}.*"))
            srgb_files = list(SRGB_DIR.glob(f"{stem}.*"))

            if not raw_files:
                missing_raw += 1
            if not srgb_files:
                missing_srgb += 1

            for p in raw_files:
                shutil.copy2(p, out_raw_dir / p.name)

            for p in srgb_files:
                shutil.copy2(p, out_srgb_dir / p.name)

            if raw_files and srgb_files:
                copied += 1

        return copied, missing_raw, missing_srgb

    # ------------------------------
    # 复制 known → meta_raw/meta_sRGB
    # ------------------------------
    print("\n--- Copying KNOWN samples ---")
    copied_k, miss_raw_k, miss_srgb_k = copy_by_stems(
        known_stems, OUT_META_RAW, OUT_META_SRGB
    )

    # ------------------------------
    # 复制 unknown → unknown_raw/unknown_sRGB
    # ------------------------------
    print("\n--- Copying UNKNOWN samples ---")
    copied_u, miss_raw_u, miss_srgb_u = copy_by_stems(
        unknown_stems, OUT_UNKNOWN_RAW, OUT_UNKNOWN_SRGB
    )

    # ------------------------------
    # 打印统计结果
    # ------------------------------
    print("\n===== 结果统计 =====")
    print(f"[KNOWN]    total stems = {len(known_stems)}")
    print(f"[KNOWN]    copied pairs = {copied_k}")
    print(f"[KNOWN]    RAW missing = {miss_raw_k}, sRGB missing = {miss_srgb_k}")
    print(f"[KNOWN OUT]  raw  → {OUT_META_RAW}")
    print(f"[KNOWN OUT]  sRGB → {OUT_META_SRGB}")

    print("")
    print(f"[UNKNOWN]  total stems = {len(unknown_stems)}")
    print(f"[UNKNOWN]  copied pairs = {copied_u}")
    print(f"[UNKNOWN]  RAW missing = {miss_raw_u}, sRGB missing = {miss_srgb_u}")
    print(f"[UNKNOWN OUT] raw  → {OUT_UNKNOWN_RAW}")
    print(f"[UNKNOWN OUT] sRGB → {OUT_UNKNOWN_SRGB}")

    print("\n=== 完成 ===")


if __name__ == "__main__":
    main()
