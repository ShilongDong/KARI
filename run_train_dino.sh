#!/bin/bash
set -e -o pipefail
# KARI 骨干规模对比 (Backbone Scaling): DINOv3 ViT-S / ViT-L 预训练
# ViT-B 已由 run_train.sh 训练 (outputs/kari_pretrain)。
# 本脚本补充 ViT-S 和 ViT-L, 用于论文 V.B Backbone Scaling 分析。
#
# 后台运行建议:  nohup ./run_train_dino.sh > outputs/run_dino.log 2>&1 &

cd /mnt/data/MedCLIP_MGCA/KARI

# source activate DLpytorch || conda activate DLpytorch

mkdir -p outputs/kari_pretrain_vits outputs/kari_pretrain_vitl

export CUDA_VISIBLE_DEVICES=1,2,3

# ---- ViT-S (feature_dim=384, batch_size=128) ----
python train_kari.py \
    --config configs/pretrain_kari_vits.json \
    --devices 3 \
    2>&1 | tee outputs/kari_pretrain_vits/train_log.txt

# ---- ViT-L (feature_dim=1024, batch_size=64, 显存占用大) ----
python train_kari.py \
    --config configs/pretrain_kari_vitl.json \
    --devices 3 \
    2>&1 | tee outputs/kari_pretrain_vitl/train_log.txt
