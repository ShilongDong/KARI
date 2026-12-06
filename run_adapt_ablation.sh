#!/bin/bash
set -e -o pipefail
# ################################################################
#   V.A 适配策略对照实验 (Adaptation Strategy Ablation)
#   对比 3 种 backbone 适配方式 (其余配置完全一致, 仅换适配策略):
#     - LLRD (本方法)     : 见 pretrain_kari.json, 已训练, 无需重跑
#     - full_ft (统一 lr) : 全参微调, w/o LLRD
#     - frozen_vit        : 冻结 DINOv3 + 顶部加 2 个可训练 ViT block
#   预训练完成后, 用各自权重在下游 (如 RSNA 1% 分类) 评测填表。
#
#   后台运行: nohup ./run_adapt_ablation.sh > outputs/run_adapt.log 2>&1 &
# ################################################################

cd /mnt/data/MedCLIP_MGCA/KARI

export CUDA_VISIBLE_DEVICES=1,2

mkdir -p outputs/adapt_full_ft outputs/adapt_frozen_vit

# # ---- 全参微调 (统一 lr, w/o LLRD) ----
# python train_kari.py \
#     --config configs/adapt_full_ft.json \
#     --devices 2 \
#     2>&1 | tee outputs/adapt_full_ft/train_log.txt

# ---- 冻结 DINOv3 + 加 ViT block ----
python train_kari.py \
    --config configs/adapt_frozen_vit.json \
    --devices 2 \
    2>&1 | tee outputs/adapt_frozen_vit/train_log.txt
