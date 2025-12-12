#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
针对单张 Nikon FiveK RAW（a0312-_DSC5579.dng）提取后续 RAW→XYZ/ISP 可能用到的 EXIF 信息：

- AsShotNeutral
- AsShotWhiteXY
- ColorMatrix1 / ColorMatrix2
- ForwardMatrix1 / ForwardMatrix2
- CameraCalibration1 / CameraCalibration2
- CalibrationIlluminant1 / CalibrationIlluminant2

默认目标文件：
  /data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/raw_test3/a0312-_DSC5579.dng

你可以用命令行参数 -i/--input 更换文件。
"""

import argparse
import pathlib
import re
import subprocess
from typing import List, Optional, Tuple


def run_exiftool_tag(path: pathlib.Path, tag: str) -> Optional[str]:
    """
    调用 exiftool 读取单个 tag，返回 stdout（去掉首尾空白）。
    若失败或无该字段，返回 None。
    """
    cmd = ["exiftool", f"-{tag}", "-s", "-s", "-s", str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"[WARN] exiftool 读取 {tag} 失败: {result.stderr.strip()}")
        return None

    out = result.stdout.strip()
    if not out:
        print(f"[WARN] 文件中没有 {tag} 字段")
        return None

    return out


def parse_floats_from_line(line: str, expected: Optional[int] = None) -> Optional[List[float]]:
    """
    从 exiftool 输出的一行字符串中解析浮点数。
    如果 expected 不为 None 且解析数量少于 expected，则返回 None。
    """
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)
    if expected is not None and len(nums) < expected:
        print(f"[WARN] 解析数字数量不足（期望 {expected} 个）：{line}")
        return None
    try:
        return [float(x) for x in nums]
    except ValueError:
        print(f"[WARN] 转换浮点数失败：{line}")
        return None


def format_matrix(vals: List[float], shape: Tuple[int, int]) -> str:
    """
    将一维 float 列表格式化为矩阵字符串。
    """
    rows, cols = shape
    if len(vals) < rows * cols:
        return f"<长度不足 {rows*cols}，实际 {len(vals)}>"

    s = []
    for r in range(rows):
        row_vals = vals[r * cols:(r + 1) * cols]
        s.append("  " + "  ".join(f"{v: .6f}" for v in row_vals))
    return "\n".join(s)


def main():
    parser = argparse.ArgumentParser(
        description="提取 Nikon RAW 中和 RAW→XYZ 相关的 EXIF 信息（ColorMatrix / ForwardMatrix / AsShotNeutral 等）"
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        default="/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/raw_test3/a0312-_DSC5579.dng",
        help="输入 RAW 文件路径（默认为 a0312-_DSC5579.dng）",
    )
    args = parser.parse_args()

    raw_path = pathlib.Path(args.input)
    if not raw_path.exists():
        print(f"[ERROR] 输入文件不存在: {raw_path}")
        return

    print(f"[INFO] 目标文件: {raw_path}\n")

    # 1) AsShotNeutral
    print("==== AsShotNeutral / AsShotWhiteXY ====")
    line_neutral = run_exiftool_tag(raw_path, "AsShotNeutral")
    if line_neutral is not None:
        vals_neutral = parse_floats_from_line(line_neutral, expected=3)
        print(f"AsShotNeutral (原始字符串): {line_neutral}")
        if vals_neutral is not None:
            print(f"AsShotNeutral (解析为数组): {vals_neutral}")
    else:
        vals_neutral = None

    line_white_xy = run_exiftool_tag(raw_path, "AsShotWhiteXY")
    if line_white_xy is not None:
        vals_white_xy = parse_floats_from_line(line_white_xy, expected=2)
        print(f"AsShotWhiteXY (原始字符串): {line_white_xy}")
        if vals_white_xy is not None:
            print(f"AsShotWhiteXY (解析为数组): {vals_white_xy}")
    print()

    # 2) CalibrationIlluminant1 / 2
    print("==== CalibrationIlluminant1 / CalibrationIlluminant2 ====")
    illum1 = run_exiftool_tag(raw_path, "CalibrationIlluminant1")
    illum2 = run_exiftool_tag(raw_path, "CalibrationIlluminant2")
    if illum1 is not None:
        print(f"CalibrationIlluminant1: {illum1}")
    if illum2 is not None:
        print(f"CalibrationIlluminant2: {illum2}")
    print()

    # 3) ColorMatrix1 / 2
    print("==== ColorMatrix1 / ColorMatrix2 (3x3) ====")
    line_cm1 = run_exiftool_tag(raw_path, "ColorMatrix1")
    if line_cm1 is not None:
        vals_cm1 = parse_floats_from_line(line_cm1, expected=9)
        print(f"ColorMatrix1 (原始字符串): {line_cm1}")
        if vals_cm1 is not None:
            print("ColorMatrix1 (解析为 3x3):")
            print(format_matrix(vals_cm1, (3, 3)))

    line_cm2 = run_exiftool_tag(raw_path, "ColorMatrix2")
    if line_cm2 is not None:
        vals_cm2 = parse_floats_from_line(line_cm2, expected=9)
        print(f"\nColorMatrix2 (原始字符串): {line_cm2}")
        if vals_cm2 is not None:
            print("ColorMatrix2 (解析为 3x3):")
            print(format_matrix(vals_cm2, (3, 3)))
    print()

    # 4) ForwardMatrix1 / 2
    print("==== ForwardMatrix1 / ForwardMatrix2 (3x3) ====")
    line_fm1 = run_exiftool_tag(raw_path, "ForwardMatrix1")
    if line_fm1 is not None:
        vals_fm1 = parse_floats_from_line(line_fm1, expected=9)
        print(f"ForwardMatrix1 (原始字符串): {line_fm1}")
        if vals_fm1 is not None:
            print("ForwardMatrix1 (解析为 3x3):")
            print(format_matrix(vals_fm1, (3, 3)))

    line_fm2 = run_exiftool_tag(raw_path, "ForwardMatrix2")
    if line_fm2 is not None:
        vals_fm2 = parse_floats_from_line(line_fm2, expected=9)
        print(f"\nForwardMatrix2 (原始字符串): {line_fm2}")
        if vals_fm2 is not None:
            print("ForwardMatrix2 (解析为 3x3):")
            print(format_matrix(vals_fm2, (3, 3)))
    print()

    # 5) CameraCalibration1 / 2
    print("==== CameraCalibration1 / CameraCalibration2 (3x3) ====")
    line_cc1 = run_exiftool_tag(raw_path, "CameraCalibration1")
    if line_cc1 is not None:
        vals_cc1 = parse_floats_from_line(line_cc1, expected=9)
        print(f"CameraCalibration1 (原始字符串): {line_cc1}")
        if vals_cc1 is not None:
            print("CameraCalibration1 (解析为 3x3):")
            print(format_matrix(vals_cc1, (3, 3)))

    line_cc2 = run_exiftool_tag(raw_path, "CameraCalibration2")
    if line_cc2 is not None:
        vals_cc2 = parse_floats_from_line(line_cc2, expected=9)
        print(f"\nCameraCalibration2 (原始字符串): {line_cc2}")
        if vals_cc2 is not None:
            print("CameraCalibration2 (解析为 3x3):")
            print(format_matrix(vals_cc2, (3, 3)))
    print()

    print("[INFO] EXIF 提取完成。")


if __name__ == "__main__":
    main()
