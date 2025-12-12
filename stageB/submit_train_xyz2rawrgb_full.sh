#!/bin/bash
#SBATCH -p dgx-a100-80g          # 分区
#SBATCH -G 4                      # 申请 GPU 数量
#SBATCH -N 1                      # 单节点
#SBATCH --ntasks=1                # 一个任务，由 torchrun 再生成多个子进程
#SBATCH -t 2-00:00:00             # 最长运行 2 天
#SBATCH -J stageB                 # Job 名
#SBATCH --mail-type=END
#SBATCH --mail-user=null
#SBATCH -o logs/%j.stdout
#SBATCH -e logs/%j.stderr

# ============================================
#   自动创建日志目录
# ============================================
mkdir -p logs

# ============================================
#   加载 Conda / Modules（按你集群情况修改）
# ============================================
# module load cuda/12.1
# source ~/.bashrc
# conda activate reraw311

# ============================================
#   记录开始时间
# ============================================
START_TIME=$(date +%s)
echo "========== JOB START =========="
echo "Node hostname : $(hostname)"
echo "SLURM_JOBID   : $SLURM_JOB_ID"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "Start time    : $(date)"
echo "==============================="
echo ""

# ============================================
#   数据与网络配置
# ============================================
# 现在我们只给“train(known-only)”目录，
# val 由 train_xyz2rawrgb_full.py 内部用 --val_ratio 自动划分
XYZ_DIR_TRAIN="/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/meta_xyz_train"
RAWRGB_DIR_TRAIN="/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/meta_rawrgb_train"

# 可切换网络结构：simple / unet_lite
ARCH="unet_lite"

# 不同架构单独存 ckpt 和 log，方便对比实验
SAVE_DIR="./checkpoints_stageB_full_${ARCH}"
LOG_ROOT="./log_${ARCH}"

EPOCHS=50          # epoch 数
BATCH=1
WORKERS=8
VAL_RATIO=0.15       # 从 meta_xyz_train 内部划 10% 做 val（带 meta loss）

# 建议：UNet Lite 用 48 起步，simple 可以用 64
if [ "${ARCH}" = "unet_lite" ]; then
  BASE_CHANNELS=48
else
  BASE_CHANNELS=64
fi

# ============================================
#   Level3 metadata 辅助任务开关
# ============================================
# 是否启用 metadata 监督（light + location）
USE_AUX_META=0   # 1 = 开启 Level3 辅助任务, 0 = 关闭

# Nikon 的 metadata JSON 路径（如果 USE_AUX_META=1 必须存在）
META_JSON_PATH="/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/Canon_EOS_5D.json"

# 辅助 loss 权重（和 train_xyz2rawrgb_full.py 对应）
LAMBDA_LIGHT=0.2
LAMBDA_LOCATION=0.2

echo "Training config:"
echo "  ARCH            : ${ARCH}"
echo "  BASE_CHANNELS   : ${BASE_CHANNELS}"
echo "  EPOCHS          : ${EPOCHS}"
echo "  BATCH           : ${BATCH}"
echo "  GPUS            : ${SLURM_GPUS_ON_NODE}"
echo "  SAVE_DIR        : ${SAVE_DIR}"
echo "  LOG_ROOT        : ${LOG_ROOT}"
echo "  USE_AUX_META    : ${USE_AUX_META}"
echo "  META_JSON_PATH  : ${META_JSON_PATH}"
echo "  XYZ_DIR_TRAIN   : ${XYZ_DIR_TRAIN}"
echo "  RAWRGB_DIR_TRAIN: ${RAWRGB_DIR_TRAIN}"
echo "  VAL_RATIO       : ${VAL_RATIO}"
echo ""

# ============================================
#   拼接 metadata 相关的参数（根据开关自动加）
# ============================================
META_ARGS=""
if [ "${USE_AUX_META}" -eq 1 ]; then
  META_ARGS="--use_aux_meta \
    --meta_json_path ${META_JSON_PATH} \
    --num_light 3 \
    --num_location 2 \
    --lambda_light ${LAMBDA_LIGHT} \
    --lambda_location ${LAMBDA_LOCATION}"
fi

# ============================================
#   启动 DDP（torchrun 自动根据 -G 的 GPU 数运行多个进程）
# ============================================
echo "Launching training with torchrun..."
torchrun --nproc_per_node=${SLURM_GPUS_ON_NODE} train_xyz2rawrgb_full.py \
  --arch "${ARCH}" \
  --xyz_dir_train "${XYZ_DIR_TRAIN}" \
  --rawrgb_dir_train "${RAWRGB_DIR_TRAIN}" \
  --batch_size ${BATCH} \
  --epochs ${EPOCHS} \
  --base_channels ${BASE_CHANNELS} \
  --save_dir "${SAVE_DIR}" \
  --log_root "${LOG_ROOT}" \
  --num_workers ${WORKERS} \
  --val_ratio ${VAL_RATIO} \
  --distributed \
  ${META_ARGS}

echo "Training complete."

# ============================================
#   记录结束时间 & 总耗时
# ============================================
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

HOURS=$((ELAPSED / 3600))
MINS=$(((ELAPSED % 3600) / 60))
SECS=$((ELAPSED % 60))

echo ""
echo "========== JOB END =========="
echo "End time       : $(date)"
printf "Total elapsed  : %02d:%02d:%02d (hh:mm:ss)\n" $HOURS $MINS $SECS
echo "============================="
