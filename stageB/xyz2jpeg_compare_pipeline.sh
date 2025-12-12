python xyz2jpeg_compare_pipeline.py \
  --xyz_dir /data/umihebi0/users/z-hu/AgentRAW/ilsvrc2012 \
  --jpeg_dir /data/umihebi0/users/z-hu/AgentRAW/ilsvrc2012 \
  --ckpt /home/mil/z-hu/workplace/StageB/checkpoints_stageB_full_unet_lite/20251210-232426/best.pth \
  --out_dir ./vis_ilsvrc2012_stageB_isp_compare \
  --device cuda \
  --num_workers 4
