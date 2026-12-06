#!/bin/bash
set -e -o pipefail   # 任一命令失败即停止; pipefail 确保捕获 python (而非 tee) 的退出码
# KARI: Disease Query Decoder with DINOv3 + Layer-wise LR Decay (Plan A)
# Architecture: DINOv3 ViT-B/16 → Transformer Decoder → CE + CL + Global
# 主要相对 V8 的改动:
#   - backbone (DINOv3) 使用单独的小 lr (base_lr * backbone_lr_scale=0.3)
#   - 在 backbone 内按 block 深度做 Layer-wise lr decay (llrd_decay=0.85)
#   - layer12 峰值 lr = 2.55e-5 (对标 DINOv2 官方 2e-5)
#   - max_epochs 40 -> 60, warmup_ratio 0.10 -> 0.15
# 使用 GPU 1,2 (2x L20 48GB，batch size 128/GPU，total 256)
#
# 后台长时间运行建议:  nohup ./run_train.sh > outputs/run_all.log 2>&1 &

cd /mnt/data/MedCLIP_MGCA/KARI

# # 激活 conda 环境 (根据服务器实际环境名修改)
# source activate DLpytorch || conda activate DLpytorch

# 创建输出目录
# mkdir -p outputs
# mkdir -p outputs/ablation_wo_multiscale outputs/ablation_wo_proto outputs/ablation_wo_cl

# 指定可见 GPU (服务器上的卡 1,2 映射为 0,1)
export CUDA_VISIBLE_DEVICES=1,2

# 启动训练 (2 卡 DDP)
python train_kari.py \
    --config configs/pretrain_kari.json \
    --devices 2 \
    2>&1 | tee outputs/train_log.txt


# ################################################################
#                      消融实验 (Ablation) 预训练
#   每个变体单独预训练, 输出到各自 output_dir (互不覆盖)。
#   预训练完成后, 用对应权重在 RSNA 1% 下游分类上评测。
#   - 完整方法 (baseline): 见上方 pretrain_kari.json
#   - w/o 多尺度  : 单尺度解码器 (创新点2)
#   - w/o Proto   : 去掉原型对齐 (创新点3-机制)
#   - w/o CL      : 去掉区域监督 (创新点3-区域)
# ################################################################

# # ---- 消融 1: w/o 多尺度 (单尺度 + CE + CL + Proto) ----
# python train_kari.py \
#     --config configs/ablation_wo_multiscale.json \
#     --devices 2 \
#     2>&1 | tee outputs/ablation_wo_multiscale/train_log.txt

# ---- 消融 2: w/o Proto (多尺度 + CE + CL) ----
# python train_kari.py \
#     --config configs/ablation_wo_proto.json \
#     --devices 2 \
#     2>&1 | tee outputs/ablation_wo_proto/train_log.txt

# # ---- 消融 3: w/o CL (多尺度 + CE + Proto) ----
# python train_kari.py \
#     --config configs/ablation_wo_cl.json \
#     --devices 2 \
#     2>&1 | tee outputs/ablation_wo_cl/train_log.txt
