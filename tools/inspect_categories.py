#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
from collections import defaultdict, Counter

# JSON 路径
JSON_INFO = {
    "Canon_EOS_5D": "/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/Canon_EOS_5D.json",
    "Nikon_D700": "/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/Nikon_D700.json",
}

OUTPUT_DIR = "./category_stats"


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def inspect_categories_count(json_path):
    """
    返回:
        counts = {
            'light': Counter({...}),
            'location': Counter({...}),
            'time': Counter({...}),
            'subject': Counter({...}),
        }
        n_total, n_with_cat
    """
    data = load_json(json_path)

    counts = defaultdict(Counter)
    n_total = 0
    n_with_cat = 0

    for img_name, meta in data.items():
        n_total += 1
        cats = meta.get("categories", None)
        if cats is None:
            continue
        n_with_cat += 1

        for k, v in cats.items():
            counts[k][str(v)] += 1

    return counts, n_total, n_with_cat


def write_stats_with_counts(file_path, title, counts, n_total, n_with_cat):
    with open(file_path, "w") as f:
        f.write(f"{title}\n")
        f.write("=" * 80 + "\n")
        f.write(f"Total images: {n_total}\n")
        f.write(f"Images with 'categories': {n_with_cat}\n")
        f.write(f"Category keys: {sorted(counts.keys())}\n")
        f.write("-" * 80 + "\n\n")

        # 每个标签
        for key in sorted(counts.keys()):
            counter = counts[key]
            total_key = sum(counter.values())
            f.write(f"[{key}]  ({len(counter)} classes, total={total_key})\n")

            # 按类别名称排序
            for v in sorted(counter.keys()):
                c = counter[v]
                pct = 100 * c / total_key
                f.write(f"    {v:12s} : {c:5d} ({pct:5.1f}%)\n")

            # extra: unknown vs known
            unknown_c = counter.get("unknown", 0)
            known_c = total_key - unknown_c
            f.write("\n")
            f.write(f"    >> known     : {known_c:5d} ({100*known_c/total_key:5.1f}%)\n")
            f.write(f"    >> unknown   : {unknown_c:5d} ({100*unknown_c/total_key:5.1f}%)\n")

            f.write("\n")

        f.write("=" * 80 + "\n")


def merge_counts(counts_list):
    """合并多个 Counter 结果"""
    merged = defaultdict(Counter)
    for counts in counts_list:
        for k, counter in counts.items():
            merged[k].update(counter)
    return merged


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_counts_per_cam = []
    all_total = []
    all_with_cat = []

    # 分开统计 Canon/Nikon
    for name, path in JSON_INFO.items():
        if not os.path.exists(path):
            print(f"[WARN] JSON not found: {path}")
            continue

        counts, n_total, n_with_cat = inspect_categories_count(path)
        all_counts_per_cam.append(counts)
        all_total.append(n_total)
        all_with_cat.append(n_with_cat)

        out_path = os.path.join(OUTPUT_DIR, f"{name}_categories_counts.txt")
        write_stats_with_counts(out_path, f"{name} category statistics", counts, n_total, n_with_cat)
        print(f"[OK] Saved: {out_path}")

    # 合并 Canon + Nikon
    if len(all_counts_per_cam) > 0:
        merged_counts = merge_counts(all_counts_per_cam)
        merged_total = sum(all_total)
        merged_with_cat = sum(all_with_cat)

        out_path = os.path.join(OUTPUT_DIR, "Canon+Nikon_merged_categories_counts.txt")
        write_stats_with_counts(
            out_path,
            "Canon + Nikon merged category statistics",
            merged_counts,
            merged_total,
            merged_with_cat,
        )
        print(f"[OK] Saved: {out_path}")

    print("\nDone. All stats with counts saved.")


if __name__ == "__main__":
    main()
