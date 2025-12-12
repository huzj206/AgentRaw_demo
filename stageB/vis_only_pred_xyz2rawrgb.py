#!/usr/bin/env python
import os
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from models.xyz2rawrgb_arch import NETWORK_REGISTRY
from PIL import Image


def to_8bit(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, 0.0, 1.0)
    return (arr * 255.0 + 0.5).astype(np.uint8)


class XYZOnlyDataset(Dataset):
    """
    只读 XYZ 的简易 Dataset，不再要求 RAW-RGB GT。

    约定：
      - xyz_dir 下是 *.npy
      - 每个 npy 形状为 (H, W, 3) 或 (3, H, W)，数值范围已经是 [0,1]
    """

    def __init__(self, xyz_dir: str, file_ext_xyz: str = ".npy"):
        self.xyz_dir = Path(xyz_dir)
        self.file_ext_xyz = file_ext_xyz

        if not self.xyz_dir.is_dir():
            raise RuntimeError(f"xyz_dir is not a directory: {self.xyz_dir}")

        self.xyz_paths = sorted(self.xyz_dir.glob(f"*{self.file_ext_xyz}"))
        if len(self.xyz_paths) == 0:
            raise RuntimeError(f"No XYZ npy found in {self.xyz_dir} with ext {self.file_ext_xyz}")

        print(f"[XYZOnlyDataset] Found {len(self.xyz_paths)} xyz npy files in {self.xyz_dir}")

    def __len__(self):
        return len(self.xyz_paths)

    def __getitem__(self, idx):
        xyz_path = self.xyz_paths[idx]
        arr = np.load(xyz_path).astype(np.float32)

        # 支持 (H, W, 3) 或 (3, H, W)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            arr = arr.transpose(2, 0, 1)  # (3, H, W)
        elif arr.ndim == 3 and arr.shape[0] == 3:
            pass  # already (3, H, W)
        else:
            raise RuntimeError(
                f"Unexpected xyz shape {arr.shape} in {xyz_path}, "
                f"expect (H, W, 3) or (3, H, W)"
            )

        xyz = torch.from_numpy(arr)  # (3, H, W)
        return {
            "xyz": xyz,
            "xyz_path": str(xyz_path),
        }


def main():
    parser = argparse.ArgumentParser(
        description="Only inference XYZ -> RAW-RGB, no GT, no metrics"
    )
    parser.add_argument("--xyz_dir", type=str, required=True, help="XYZ npy directory")
    parser.add_argument("--ckpt", type=str, required=True, help="checkpoint path")
    parser.add_argument("--out_dir", type=str, required=True, help="output dir")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--base_channels", type=int, default=-1)
    parser.add_argument("--arch", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # -----------------------------
    # Load checkpoint
    # -----------------------------
    try:
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(args.ckpt, map_location=device)

    train_args = ckpt.get("args", {})

    # arch：优先命令行，否则从 ckpt 恢复
    if args.arch is not None:
        arch = args.arch
    else:
        arch = train_args.get("arch", "simple")

    if arch not in NETWORK_REGISTRY:
        raise ValueError(f"Unknown arch '{arch}'. Available: {list(NETWORK_REGISTRY.keys())}")

    # base_channels：优先命令行，否则从 ckpt 恢复
    if args.base_channels > 0:
        base_channels = args.base_channels
    else:
        base_channels = train_args.get("base_channels", 32)

    # aux meta：这里仍然按 ckpt 配，但推理时不提供 meta
    if arch == "unet_lite":
        use_aux_meta = bool(train_args.get("use_aux_meta", False))
        num_light = int(train_args.get("num_light", 3))
        num_location = int(train_args.get("num_location", 2))
    else:
        use_aux_meta = False
        num_light = None
        num_location = None

    print(f"Loaded checkpoint from: {args.ckpt}")
    print(f"Using arch        = '{arch}'")
    print(f"base_channels     = {base_channels}")
    print(f"use_aux_meta      = {use_aux_meta}")
    print("xyz_dir           =", args.xyz_dir)
    print("out_dir           =", args.out_dir)

    # -----------------------------
    # Dataset: 只读 XYZ，不需要 RAW-RGB GT
    # -----------------------------
    dataset = XYZOnlyDataset(
        xyz_dir=args.xyz_dir,
        file_ext_xyz=".npy",
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # -----------------------------
    # Build model
    # -----------------------------
    if arch == "unet_lite":
        model = NETWORK_REGISTRY[arch](
            base_channels=base_channels,
            use_aux_meta=use_aux_meta,
            num_light=num_light,
            num_location=num_location,
        ).to(device)
    else:
        model = NETWORK_REGISTRY[arch](base_channels=base_channels).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # -----------------------------
    # Inference loop
    # -----------------------------
    print("Running inference only (XYZ -> RAW-RGB)...")
    pbar = tqdm(loader, ncols=120)

    with torch.no_grad():
        for batch in pbar:
            xyz = batch["xyz"].to(device)  # (1, 3, H, W) after DataLoader
            xyz_path = Path(batch["xyz_path"][0])
            stem = xyz_path.stem  # e.g. n01440764_18_pred_xyz

            # 把 *_pred_xyz 替换成 *_pred_rawrgb 更干净一点
            if stem.endswith("_pred_xyz"):
                out_stem = stem[:-len("_pred_xyz")] + "_pred_rawrgb"
            else:
                out_stem = stem + "_pred_rawrgb"

            out = model(xyz)
            if isinstance(out, dict):
                pred = out["pred_raw"]
            else:
                pred = out

            pr = pred[0].cpu().numpy().transpose(1, 2, 0)  # (H, W, 3)
            pr = np.clip(pr, 0.0, 1.0)

            # save .npy
            npy_path = Path(args.out_dir) / f"{out_stem}.npy"
            np.save(npy_path, pr)

            # save preview png
            png = to_8bit(pr)
            png_path = Path(args.out_dir) / f"{out_stem}.png"
            Image.fromarray(png).save(png_path)

            pbar.set_postfix({"saved": out_stem})

    print("Done!")
    print(f"Results saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
