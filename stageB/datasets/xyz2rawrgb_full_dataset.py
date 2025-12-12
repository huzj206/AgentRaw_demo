import os
import glob
from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import Dataset


class XYZ2RawRGBFullDataset(Dataset):
    """
    一次性读整张 XYZ 和 RAW-RGB，用于 full-image 训练/测试。
    XYZ:      (H, W, 3) .npy
    RAW-RGB:  (H, W, 3) .npy  (由 preprocess_dng_to_rawrgb.py 生成的 *_full.npy)

    可选：加载 metadata JSON，并在 __getitem__ 中返回 light_id / loc_id。
    现在约定：只要 use_meta=True，则 train/val/test 都必须有有效 (light, location) 标签，
    否则直接 RuntimeError。
    """

    def __init__(self,
                 xyz_dir,
                 rawrgb_dir,
                 file_ext_xyz=".npy",
                 file_ext_rawrgb=".npy",
                 xyz_scale=1.0,
                 rawrgb_scale=1.0,
                 meta_json_path=None,
                 use_meta=False,
                 split="train",          # "train" / "val" / "test"，现在仅用于日志显示
                 light_classes=None,
                 location_classes=None):
        """
        参数说明：
            xyz_dir, rawrgb_dir: 对应目录
            meta_json_path: Nikon_D700.json / Canon_EOS_5D.json 等路径
            use_meta: 是否启用 metadata（带辅助任务时设为 True）
            split: "train" / "val" / "test"，仅用于日志，不影响逻辑
            light_classes: e.g. ["artificial", "mixed", "sun_sky"]
            location_classes: e.g. ["indoor", "outdoor"]
        """
        super().__init__()
        self.xyz_dir = Path(xyz_dir)
        self.rawrgb_dir = Path(rawrgb_dir)
        self.file_ext_xyz = file_ext_xyz
        self.file_ext_rawrgb = file_ext_rawrgb
        self.xyz_scale = xyz_scale
        self.rawrgb_scale = rawrgb_scale

        self.use_meta = use_meta
        self.meta_json_path = meta_json_path
        self.split = split  # 仅用于打印

        # -------------------------
        # 找到所有 XYZ-RAW 对
        # -------------------------
        self.xyz_paths = sorted(glob.glob(str(self.xyz_dir / f"*{self.file_ext_xyz}")))
        if len(self.xyz_paths) == 0:
            raise RuntimeError(f"No XYZ files found in {self.xyz_dir} with ext {self.file_ext_xyz}")

        self.pairs = []
        for xyz_path in self.xyz_paths:
            xyz_path = Path(xyz_path)
            stem = xyz_path.stem  # 例如 a0312-_DSC5579
            rawrgb_path = self.rawrgb_dir / f"{stem}_full{self.file_ext_rawrgb}"
            if not rawrgb_path.exists():
                raise RuntimeError(f"RAW-RGB full npy not found for {xyz_path}: expected {rawrgb_path}")
            self.pairs.append((xyz_path, rawrgb_path))

        print(f"[XYZ2RawRGBFullDataset] split={self.split} | Found {len(self.pairs)} image pairs.")
        for x, y in self.pairs:
            print(f"  XYZ: {x.name}  <->  RAW-RGB: {y.name}")

        # 当前目录下所有 stem（用于和 meta_json 对齐检查）
        self.stems = [Path(p[0]).stem for p in self.pairs]

        # -------------------------
        # 可选：加载 metadata JSON，并建立 stem -> (light_id, loc_id) 映射
        # -------------------------
        self.stem_to_labels = None
        if self.use_meta:
            if self.meta_json_path is None:
                raise ValueError("use_meta=True 但未提供 meta_json_path。")

            # 默认类别（如果未显式给出）
            if light_classes is None:
                # 你当前 Nikon 的 known 类别
                light_classes = ["artificial", "mixed", "sun_sky"]
            if location_classes is None:
                location_classes = ["indoor", "outdoor"]

            self.light_classes = list(light_classes)
            self.location_classes = list(location_classes)
            self.light_to_id = {v: i for i, v in enumerate(self.light_classes)}
            self.loc_to_id = {v: i for i, v in enumerate(self.location_classes)}

            print("[XYZ2RawRGBFullDataset] use_meta=True")
            print(f"  meta_json_path: {self.meta_json_path}")
            print(f"  light_classes: {self.light_classes}")
            print(f"  location_classes: {self.location_classes}")

            with open(self.meta_json_path, "r") as f:
                meta_all = json.load(f)

            # ---- 统一按 stem 做 key：兼容 "xxx.dng" 或 "xxx" 两种情况 ----
            meta_by_stem = {}
            for key, meta in meta_all.items():
                s = Path(key).stem  # 去掉扩展名
                meta_by_stem[s] = meta

            # 预构建当前目录下的 stem -> (light_id, loc_id)
            stem_to_labels = {}
            unknown_or_invalid = 0

            for stem in self.stems:
                meta = meta_by_stem.get(stem, None)
                if meta is None:
                    unknown_or_invalid += 1
                    continue

                cats = meta.get("categories", None)
                if cats is None:
                    unknown_or_invalid += 1
                    continue

                light_str = str(cats.get("light", "unknown"))
                loc_str = str(cats.get("location", "unknown"))

                # 只收集在 known 类别里的样本；unknown 或不在类表中的直接算 invalid
                if (light_str not in self.light_to_id) or (loc_str not in self.loc_to_id):
                    unknown_or_invalid += 1
                    continue

                light_id = self.light_to_id[light_str]
                loc_id = self.loc_to_id[loc_str]
                stem_to_labels[stem] = (light_id, loc_id)

            print(f"[XYZ2RawRGBFullDataset] (split={self.split}) "
                  f"Valid metadata labels for {len(stem_to_labels)} stems in this directory.")
            print(f"[XYZ2RawRGBFullDataset] (split={self.split}) "
                  f"Invalid / unknown stems: {unknown_or_invalid}")

            # 现在：只要 use_meta=True，就要求所有样本必须有有效标签
            if unknown_or_invalid > 0:
                raise RuntimeError(
                    f"[XYZ2RawRGBFullDataset] use_meta=True 但有 {unknown_or_invalid} 个样本 "
                    f"在 meta_json 中没有有效 (light,location) 标签。\n"
                    f"请检查：\n"
                    f"  1) 预处理是否真的是 known-only 目录；\n"
                    f"  2) meta_json_path 是否和当前相机/子集对应；\n"
                    f"  3) light_classes/location_classes 是否和预处理保持一致。"
                )

            self.stem_to_labels = stem_to_labels

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        xyz_path, rawrgb_path = self.pairs[idx]

        xyz = np.load(xyz_path).astype(np.float32)        # (H, W, 3)
        rawrgb = np.load(rawrgb_path).astype(np.float32)  # (H, W, 3)

        if xyz.shape != rawrgb.shape:
            raise RuntimeError(
                f"Shape mismatch: XYZ {xyz.shape} vs RAW-RGB {rawrgb.shape} "
                f"for {xyz_path.name}"
            )

        xyz *= self.xyz_scale
        rawrgb *= self.rawrgb_scale

        # 转为 (C, H, W)
        xyz = np.transpose(xyz, (2, 0, 1))
        rawrgb = np.transpose(rawrgb, (2, 0, 1))

        xyz_tensor = torch.from_numpy(xyz)        # (3, H, W)
        rawrgb_tensor = torch.from_numpy(rawrgb)  # (3, H, W)

        sample = {
            "xyz": xyz_tensor,
            "rawrgb": rawrgb_tensor,
            "xyz_path": str(xyz_path),
            "rawrgb_path": str(rawrgb_path),
        }

        # 只要 use_meta=True，就强制要求每个样本都有 label
        if self.use_meta:
            if self.stem_to_labels is None:
                raise RuntimeError("use_meta=True 但 stem_to_labels 为空。初始化是否成功？")

            stem = xyz_path.stem
            if stem not in self.stem_to_labels:
                # 理论上在 __init__ 已经保证不会发生；这里再兜底一次
                raise RuntimeError(
                    f"No (light,location) labels found for stem '{stem}'. "
                    f"请检查 meta_json 和预处理脚本。"
                )

            light_id, loc_id = self.stem_to_labels[stem]
            sample["light_id"] = torch.tensor(light_id, dtype=torch.long)
            sample["loc_id"] = torch.tensor(loc_id, dtype=torch.long)

        return sample
