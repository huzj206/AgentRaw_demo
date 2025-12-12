#!/usr/bin/env python
import os
import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn.functional as F  # for cross_entropy

from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from datasets.xyz2rawrgb_full_dataset import XYZ2RawRGBFullDataset
from models.xyz2rawrgb_arch import NETWORK_REGISTRY

from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# =========================================================
# argparse
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Full-image XYZ->RAW-RGB training with optional metadata aux-task (DDP supported)"
    )

    # ---- 数据路径 ----
    parser.add_argument(
        "--xyz_dir_train",
        type=str,
        default="/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/meta_xyz_train",
        help="训练用 XYZ 目录（known-only）",
    )
    parser.add_argument(
        "--rawrgb_dir_train",
        type=str,
        default="/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/meta_rawrgb_train",
        help="训练用 RAW-RGB 目录（known-only）",
    )

    parser.add_argument(
        "--xyz_dir_val",
        type=str,
        default="",
        help="验证用 XYZ 目录；留空表示从 train 里按 val_ratio 自动划分",
    )
    parser.add_argument(
        "--rawrgb_dir_val",
        type=str,
        default="",
        help="验证用 RAW-RGB 目录；留空表示从 train 里按 val_ratio 自动划分",
    )

    # ---- 训练超参 ----
    parser.add_argument("--batch_size", type=int, default=1,
                        help="full-image 训练显存占用大，建议从 1 开始，根据 GPU 逐渐调大")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader 的 num_workers")
    parser.add_argument("--epochs", type=int, default=5,
                        help="训练 epoch 数")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--save_dir", type=str, default="./checkpoints_stageB_full",
                        help="checkpoint 根目录（每次运行会再加时间戳子目录）")
    parser.add_argument("--log_root", type=str, default="./log",
                        help="日志根目录，每次运行创建一个时间戳子目录")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--base_channels", type=int, default=32,
                        help="网络宽度，越大表达能力越强但显存占用也越高")
    parser.add_argument("--val_ratio", type=float, default=0.2,
                        help="当不指定 val 路径时，从 train 中自动划出的 val 比例")
    parser.add_argument("--seed", type=int, default=42,
                        help="用于自动 train/val 划分的随机种子")

    # ---- DDP ----
    parser.add_argument("--distributed", action="store_true",
                        help="是否使用 DDP 进行多 GPU 训练")

    # ---- 网络结构 ----
    parser.add_argument("--arch", type=str, default="simple",
                        help="选择网络结构: simple / unet_lite")

    # ---- metadata 辅助任务 ----
    parser.add_argument("--use_aux_meta", action="store_true",
                        help="在 unet_lite 中启用 metadata 辅助任务 (light/location classification)")
    parser.add_argument("--num_light", type=int, default=3,
                        help="light 分类类别数（不含 unknown），例如 [artificial, mixed, sun_sky] -> 3")
    parser.add_argument("--num_location", type=int, default=2,
                        help="location 分类类别数（不含 unknown），例如 [indoor, outdoor] -> 2")
    parser.add_argument("--lambda_light", type=float, default=0.2,
                        help="辅助任务 light CE loss 的权重")
    parser.add_argument("--lambda_location", type=float, default=0.2,
                        help="辅助任务 location CE loss 的权重")
    parser.add_argument("--meta_json_path", type=str, default=None,
                        help="metadata JSON 路径（例如 Nikon_D700.json），仅在 --use_aux_meta 时使用")

    return parser.parse_args()


# =========================================================
# DDP helpers
# =========================================================
def setup_distributed(args):
    if not args.distributed:
        args.rank = 0
        args.world_size = 1
        args.local_rank = 0
        return

    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        raise RuntimeError("Distributed training requires RANK and WORLD_SIZE in environment.")

    args.rank = int(os.environ["RANK"])
    args.world_size = int(os.environ["WORLD_SIZE"])
    args.local_rank = int(os.environ.get("LOCAL_RANK", 0))

    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    dist.barrier()


def cleanup_distributed(args):
    if args.distributed and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(args):
    return (not args.distributed) or (args.rank == 0)


# =========================================================
# metrics helper
# =========================================================
def tensor_to_np_img(tensor):
    """
    tensor: (3, H, W), float32, [0,1]
    -> numpy: (H, W, 3), float32, [0,1]
    """
    arr = tensor.detach().cpu().numpy()
    arr = np.transpose(arr, (1, 2, 0))  # (H, W, 3)
    arr = np.clip(arr, 0.0, 1.0)
    return arr


def evaluate_on_val(model, val_loader, device, epoch=None, use_aux_meta=False):
    """
    在 val 集上计算：平均 L1, PSNR, SSIM，
    如果 use_aux_meta=True 且模型输出 dict + 有 light_id/loc_id，则额外算 CE loss。

    返回:
        avg_l1, avg_psnr, avg_ssim, avg_light_ce, avg_loc_ce
    """
    model.eval()
    l1_loss_fn = nn.L1Loss(reduction="mean")

    ce_light_fn = nn.CrossEntropyLoss(reduction="mean")
    ce_loc_fn = nn.CrossEntropyLoss(reduction="mean")

    total_l1 = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    total_light_ce = 0.0
    total_loc_ce = 0.0
    n_samples = 0

    desc = f"Val Epoch {epoch}" if epoch is not None else "Val"
    val_pbar = tqdm(val_loader, desc=desc, ncols=120)

    with torch.no_grad():
        for batch in val_pbar:
            xyz = batch["xyz"].to(device)          # (B, 3, H, W)
            rawrgb = batch["rawrgb"].to(device)    # (B, 3, H, W)

            out = model(xyz)
            if isinstance(out, dict):
                pred = out["pred_raw"]
            else:
                pred = out

            # --- 主任务 L1 ---
            l1 = l1_loss_fn(pred, rawrgb).item()

            # --- PSNR & SSIM ---
            B = xyz.size(0)
            psnr_sum = 0.0
            ssim_sum = 0.0
            for i in range(B):
                gt_np = tensor_to_np_img(rawrgb[i])   # (H, W, 3)
                pr_np = tensor_to_np_img(pred[i])     # (H, W, 3)

                psnr_val = peak_signal_noise_ratio(gt_np, pr_np, data_range=1.0)
                ssim_val = structural_similarity(gt_np, pr_np, data_range=1.0, channel_axis=-1)

                psnr_sum += psnr_val
                ssim_sum += ssim_val

            avg_psnr_batch = psnr_sum / B
            avg_ssim_batch = ssim_sum / B

            # --- 辅助任务 CE（如果有的话）---
            light_ce_batch = 0.0
            loc_ce_batch = 0.0
            if use_aux_meta and isinstance(out, dict) and "light_id" in batch and "loc_id" in batch:
                light_id = batch["light_id"].to(device)      # (B,)
                loc_id = batch["loc_id"].to(device)          # (B,)
                logits_light = out["logits_light"]           # (B, num_light)
                logits_loc = out["logits_location"]          # (B, num_location)

                light_ce_batch = ce_light_fn(logits_light, light_id).item()
                loc_ce_batch = ce_loc_fn(logits_loc, loc_id).item()

            total_l1 += l1 * B
            total_psnr += avg_psnr_batch * B
            total_ssim += avg_ssim_batch * B
            total_light_ce += light_ce_batch * B
            total_loc_ce += loc_ce_batch * B
            n_samples += B

            val_pbar.set_postfix({
                "L1": f"{l1:.5f}",
                "PSNR": f"{avg_psnr_batch:.2f}",
                "SSIM": f"{avg_ssim_batch:.3f}",
                "L_light": f"{light_ce_batch:.3f}",
                "L_loc": f"{loc_ce_batch:.3f}",
            })

    if n_samples == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    avg_l1 = total_l1 / n_samples
    avg_psnr = total_psnr / n_samples
    avg_ssim = total_ssim / n_samples
    avg_light_ce = total_light_ce / n_samples
    avg_loc_ce = total_loc_ce / n_samples

    return avg_l1, avg_psnr, avg_ssim, avg_light_ce, avg_loc_ce


# =========================================================
# main
# =========================================================
def main():
    args = parse_args()

    # -----------------------
    #  初始化 DDP
    # -----------------------
    setup_distributed(args)
    main_proc = is_main_process(args)

    # -----------------------
    #  日志 / checkpoint / TensorBoard 目录（只在 rank0 创建）
    # -----------------------
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    if main_proc:
        log_dir = os.path.join(args.log_root, timestamp)
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "train.log")

        tb_log_dir = os.path.join(log_dir, "tb")
        os.makedirs(tb_log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=tb_log_dir)

        save_dir = os.path.join(args.save_dir, timestamp)
        os.makedirs(save_dir, exist_ok=True)
    else:
        log_dir = None
        log_path = None
        tb_log_dir = None
        writer = None
        save_dir = None

    def log(msg):
        if main_proc:
            print(msg)
            with open(log_path, "a") as f:
                f.write(msg + "\n")

    if main_proc:
        log("==== StageB XYZ->RAW-RGB full-image training ====")
        log(f"Timestamp: {timestamp}")
        for k, v in vars(args).items():
            log(f"{k}: {v}")
        log(f"Log dir:      {log_dir}")
        log(f"TB log dir:   {tb_log_dir}")
        log(f"Save dir:     {save_dir}")
        log("=============================================")

    # -----------------------
    #  构建 Dataset（两种模式）
    # -----------------------
    # 1) 检查是否指定了 val 目录
    use_explicit_val = (args.xyz_dir_val.strip() != "") and (args.rawrgb_dir_val.strip() != "")

    if args.use_aux_meta and args.meta_json_path is None:
        raise ValueError("use_aux_meta=True 但未提供 --meta_json_path。")

    if use_explicit_val:
        # ---- 模式 A：显式给了 train/val 目录 ----
        if main_proc:
            log("Using explicit train/val dirs.")

        train_set = XYZ2RawRGBFullDataset(
            xyz_dir=args.xyz_dir_train,
            rawrgb_dir=args.rawrgb_dir_train,
            file_ext_xyz=".npy",
            file_ext_rawrgb=".npy",
            xyz_scale=1.0,
            rawrgb_scale=1.0,
            meta_json_path=args.meta_json_path,
            use_meta=args.use_aux_meta,
        )

        val_set = XYZ2RawRGBFullDataset(
            xyz_dir=args.xyz_dir_val,
            rawrgb_dir=args.rawrgb_dir_val,
            file_ext_xyz=".npy",
            file_ext_rawrgb=".npy",
            xyz_scale=1.0,
            rawrgb_scale=1.0,
            meta_json_path=args.meta_json_path,
            use_meta=args.use_aux_meta,   # 现在 val 也用 meta（known-only）
        )

        n_train = len(train_set)
        n_val = len(val_set)
        n_total = n_train + n_val

    else:
        # ---- 模式 B：只有 train 目录，从中自动切分 train/val ----
        if main_proc:
            log("No explicit val dirs. Will split from train by val_ratio.")

        full_dataset = XYZ2RawRGBFullDataset(
            xyz_dir=args.xyz_dir_train,
            rawrgb_dir=args.rawrgb_dir_train,
            file_ext_xyz=".npy",
            file_ext_rawrgb=".npy",
            xyz_scale=1.0,
            rawrgb_scale=1.0,
            meta_json_path=args.meta_json_path,
            use_meta=args.use_aux_meta,   # full set 都带 meta（known-only）
        )

        n_total = len(full_dataset)
        if n_total <= 1 or args.val_ratio <= 0.0:
            n_val = 0
        else:
            n_val = max(1, int(round(n_total * args.val_ratio)))
            n_val = min(n_val, n_total - 1)
        n_train = n_total - n_val

        if n_val > 0:
            g = torch.Generator().manual_seed(args.seed)
            train_set, val_set = random_split(full_dataset, [n_train, n_val], generator=g)
        else:
            train_set = full_dataset
            val_set = None

        if main_proc:
            log(f"[Auto split] total={n_total}, train={n_train}, val={n_val} (ratio={args.val_ratio:.2f})")

    # -----------------------
    #  DataLoader
    # -----------------------
    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_set,
            num_replicas=args.world_size,
            rank=args.rank,
            shuffle=True,
        )
    else:
        train_sampler = None

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # 注意：val_loader 仍然只在 main_proc 上创建
    if (val_set is not None) and main_proc:
        val_loader = DataLoader(
            val_set,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
    else:
        val_loader = None

    # -----------------------
    #  Model / Optimizer
    # -----------------------
    if args.distributed:
        device = torch.device(f"cuda:{args.local_rank}")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.arch not in NETWORK_REGISTRY:
        raise ValueError(f"Unknown architecture {args.arch}, available: {list(NETWORK_REGISTRY.keys())}")

    if args.arch == "unet_lite":
        model = NETWORK_REGISTRY[args.arch](
            base_channels=args.base_channels,
            use_aux_meta=args.use_aux_meta,
            num_light=args.num_light,
            num_location=args.num_location,
        ).to(device)
    else:
        model = NETWORK_REGISTRY[args.arch](base_channels=args.base_channels).to(device)

    if args.distributed:
        model = DDP(model, device_ids=[args.local_rank], output_device=args.local_rank)

    criterion_raw = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    if main_proc:
        log(f"Start full-image training on {device}")
        log(f"  distributed: {args.distributed}, world_size: {args.world_size if args.distributed else 1}")
        log(f"  #train images: {n_train}, #val images: {n_val}")
        log(f"  batch_size: {args.batch_size}")
        log(f"  base_channels: {args.base_channels}")
        log(f"  arch: {args.arch}, use_aux_meta: {args.use_aux_meta}")
        log(f"  meta_json_path: {args.meta_json_path}")

    global_step = 0
    best_val_psnr = -1e9
    best_ckpt_path = None

    # -----------------------
    #  Training Loop
    # -----------------------
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_raw_loss = 0.0
        running_light_loss = 0.0
        running_loc_loss = 0.0

        if args.distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        if main_proc:
            log(f"\n===== Epoch {epoch:03d}/{args.epochs} =====")
            train_iter = tqdm(train_loader, desc=f"Train Epoch {epoch}", ncols=120)
        else:
            train_iter = train_loader

        for i, batch in enumerate(train_iter):
            xyz = batch["xyz"].to(device)          # (B, 3, H, W)
            rawrgb = batch["rawrgb"].to(device)    # (B, 3, H, W)

            optimizer.zero_grad()
            out = model(xyz)

            if isinstance(out, dict):
                pred = out["pred_raw"]
            else:
                pred = out

            loss_raw = criterion_raw(pred, rawrgb)
            loss = loss_raw
            loss_light = torch.tensor(0.0, device=device)
            loss_loc = torch.tensor(0.0, device=device)

            # metadata 辅助 loss（仅在 unet_lite + use_aux_meta 时使用）
            if args.arch == "unet_lite" and args.use_aux_meta and isinstance(out, dict):
                if "light_id" in batch and "loc_id" in batch:
                    light_id = batch["light_id"].to(device)
                    loc_id = batch["loc_id"].to(device)

                    logits_light = out["logits_light"]
                    logits_loc = out["logits_location"]

                    loss_light = F.cross_entropy(logits_light, light_id)
                    loss_loc = F.cross_entropy(logits_loc, loc_id)

                    loss = loss_raw + args.lambda_light * loss_light + args.lambda_location * loss_loc

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_raw_loss += loss_raw.item()
            running_light_loss += loss_light.item()
            running_loc_loss += loss_loc.item()

            if main_proc:
                global_step += 1
                mean_loss = running_loss / (i + 1)
                mean_raw = running_raw_loss / (i + 1)
                mean_l = running_light_loss / (i + 1)
                mean_loc = running_loc_loss / (i + 1)

                train_iter.set_postfix({
                    "loss": f"{loss.item():.5f}",
                    "L_raw": f"{loss_raw.item():.5f}",
                    "L_light": f"{loss_light.item():.4f}",
                    "L_loc": f"{loss_loc.item():.4f}",
                    "mean_loss": f"{mean_loss:.5f}",
                })

                log(f"[Epoch {epoch:03d}] Step {i+1:04d} "
                    f"Train total: {loss.item():.6f}, "
                    f"L_raw: {loss_raw.item():.6f}, "
                    f"L_light: {loss_light.item():.6f}, "
                    f"L_loc: {loss_loc.item():.6f} "
                    f"(mean_total: {mean_loss:.6f}, mean_raw: {mean_raw:.6f})")

                if writer is not None:
                    writer.add_scalar("train/L_total_step", loss.item(), global_step)
                    writer.add_scalar("train/L_raw_step", loss_raw.item(), global_step)
                    if args.use_aux_meta and isinstance(out, dict):
                        writer.add_scalar("train/L_light_step", loss_light.item(), global_step)
                        writer.add_scalar("train/L_loc_step", loss_loc.item(), global_step)

        # ========== 方案 B：Epoch 结束后，用 barrier 保证所有 rank 同步 ==========
        if args.distributed:
            dist.barrier()   # 所有 rank 都先结束训练，再进入验证或等待

        # --- 只在 rank0 上做 val & checkpoint ---
        if val_loader is not None and main_proc:
            model_for_eval = model
            if isinstance(model, DDP):
                model_for_eval = model.module

            val_l1, val_psnr, val_ssim, val_l_light, val_l_loc = evaluate_on_val(
                model_for_eval, val_loader, device, epoch=epoch, use_aux_meta=args.use_aux_meta
            )

            log(f"[Epoch {epoch:03d}] VAL  L1: {val_l1:.6f}, "
                f"PSNR: {val_psnr:.2f} dB, SSIM: {val_ssim:.4f}, "
                f"L_light: {val_l_light:.4f}, L_loc: {val_l_loc:.4f}")

            if writer is not None:
                writer.add_scalar("val/L1", val_l1, epoch)
                writer.add_scalar("val/PSNR", val_psnr, epoch)
                writer.add_scalar("val/SSIM", val_ssim, epoch)
                if args.use_aux_meta:
                    writer.add_scalar("val/L_light", val_l_light, epoch)
                    writer.add_scalar("val/L_loc", val_l_loc, epoch)

            if val_psnr > best_val_psnr:
                best_val_psnr = val_psnr
                best_ckpt_path = os.path.join(save_dir, "best.pth")
                model_to_save = model_for_eval
                torch.save({
                    "epoch": epoch,
                    "model_state": model_to_save.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "args": vars(args),
                    "timestamp": timestamp,
                    "best_val_psnr": best_val_psnr,
                    "best_val_ssim": val_ssim,
                    "best_val_l1": val_l1,
                    "best_val_L_light": val_l_light,
                    "best_val_L_loc": val_l_loc,
                }, best_ckpt_path)
                log(f"[Epoch {epoch:03d}] New best PSNR={best_val_psnr:.2f} dB -> {best_ckpt_path}")
        elif main_proc:
            log(f"[Epoch {epoch:03d}] No validation set, skipped val evaluation.")

        # ========== 方案 B：验证结束后再来一次 barrier，所有 rank 对齐再进入下一个 epoch ==========
        if args.distributed:
            dist.barrier()

    if main_proc:
        log("Full-image training finished.")
        if best_val_psnr > -1e8 and best_ckpt_path is not None:
            log(f"Best checkpoint: {best_ckpt_path} (PSNR={best_val_psnr:.2f} dB)")
        else:
            log("No best checkpoint saved (no validation set).")

        if writer is not None:
            writer.close()

    cleanup_distributed(args)


if __name__ == "__main__":
    main()
