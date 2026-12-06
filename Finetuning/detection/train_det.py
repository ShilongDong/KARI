"""
下游目标检测训练脚本 (仿分割任务写法)。

用法:
    python train_det.py --config configs/rsna_det.yaml --gpu 0 --data_pct 0.1

设计:
  - YAML 配置驱动
  - DINOv3 backbone + YOLOv3 检测头, 全参数微调
  - YOLOLoss (三尺度)
  - AdamW + Cosine LR
  - val mAP 最优时保存模型并跑测试
"""
import argparse
import os
import sys
import json
import time
import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from models.deit_yolo import build_detector
from utils.yolo_loss import YOLOLoss
from dataset.dataset import RSNA2018_Det_Dataset, ChestXDet10_Det_Dataset
from test_det import evaluate, test


def get_dataset_cls(config):
    """按 config['dataset'] 选择检测数据集类。"""
    name = str(config.get("dataset", "rsna")).lower()
    if name in ("chestxdet10", "chestxdet", "chestx-det10"):
        return ChestXDet10_Det_Dataset
    return RSNA2018_Det_Dataset


def load_pretrained_backbone(model, pretrain_path):
    """从 KARI 预训练 ckpt 加载 img_encoder 权重到检测 backbone。"""
    checkpoint = torch.load(pretrain_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    prefix = "img_encoder."
    # 检测 backbone 路径: backbone.encoder.<...>
    encoder_state = {
        f"backbone.encoder.{k[len(prefix):]}": v
        for k, v in state_dict.items()
        if k.startswith(prefix)
    }
    model_dict = model.state_dict()
    matched = {k: v for k, v in encoder_state.items() if k in model_dict}
    model_dict.update(matched)
    model.load_state_dict(model_dict)
    print(f"Loaded pretrained img_encoder: {len(matched)}/{len(encoder_state)} keys matched")


def train_one_epoch(model, yolo_losses, loader, optimizer, device, epoch):
    model.train()
    losses = []
    for i, sample in enumerate(loader):
        imgs = sample["imgs"].to(device, non_blocking=True)
        labels = sample["labels"].to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss_total = 0
        for j in range(3):
            loss_item = yolo_losses[j](outputs[j], labels)
            loss_total = loss_total + loss_item[0]
        loss_total.backward()
        optimizer.step()
        losses.append(loss_total.item())
        if i % 50 == 0:
            print(f"  Epoch {epoch} [{i}/{len(loader)}] loss={loss_total.item():.4f}")
    return float(np.mean(losses))


def main(args, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = config.get("num_classes", 1)
    imsize = config.get("image_res", 224)
    max_epoch = config["schedular"]["epochs"]

    # ============ 数据集 ============
    print("Creating dataset")
    data_root = config.get("data_root", "")
    Dataset_cls = get_dataset_cls(config)
    max_objects = config.get("max_objects", 10)
    train_dataset = Dataset_cls(
        config["train_file"], root=data_root, is_train=True,
        pct=config["data_pct"], imsize=imsize, max_objects=max_objects)
    print("Number of training samples:", len(train_dataset))
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"],
                              num_workers=4, pin_memory=True, shuffle=True, drop_last=False)

    val_dataset = Dataset_cls(
        config["valid_file"], root=data_root, is_train=False, imsize=imsize,
        max_objects=max_objects)
    val_loader = DataLoader(val_dataset,
                            batch_size=config.get("test_batch_size", config["batch_size"]),
                            num_workers=4, pin_memory=True, shuffle=False)

    # ============ 模型 ============
    model = build_detector(num_classes=num_classes, image_size=imsize,
                           config_path=config.get("config_path"))
    if config.get("pretrain"):
        load_pretrained_backbone(model, config["pretrain"])
    model = model.to(device)

    yolo_losses = [YOLOLoss(model.anchors[i].tolist(), num_classes, (imsize, imsize))
                   for i in range(3)]

    # ============ 优化器 & 调度 ============
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["optimizer"]["lr"],
        weight_decay=config["optimizer"].get("weight_decay", 0.02),
        betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epoch, eta_min=config["schedular"].get("min_lr", 1e-6))

    # ============ 恢复 ============
    start_epoch = 0
    if args.checkpoint and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        print("Resumed from", args.checkpoint)

    # ============ 训练 ============
    print("Start training")
    start_time = time.time()
    best_val_map = 0.0
    patience = config["schedular"].get("patience", 0)
    patience_counter = 0

    for epoch in range(start_epoch, max_epoch):
        train_loss = train_one_epoch(model, yolo_losses, train_loader, optimizer, device, epoch)
        scheduler.step()

        val_result = evaluate(model, yolo_losses, val_loader, device, num_classes,
                              conf_thres=config.get("conf_thres", 0.5),
                              nms_thres=config.get("nms_thres", 0.5))
        val_map = float(val_result["map"])
        val_map50 = float(val_result["map_50"])
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} "
              f"val_mAP={val_map:.4f} val_mAP@0.5={val_map50:.4f}")

        log_stats = {"epoch": epoch, "train_loss": train_loss,
                     "val_mAP": val_map, "val_mAP@0.5": val_map50}
        with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
            f.write(json.dumps(log_stats) + "\n")

        save_obj = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "config": config, "epoch": epoch}
        torch.save(save_obj, os.path.join(args.output_dir, "checkpoint_state.pth"))

        if val_map > best_val_map:
            patience_counter = 0
            best_val_map = val_map
            torch.save(save_obj, os.path.join(args.output_dir, "best_valid.pth"))
        else:
            patience_counter += 1
            if patience > 0 and patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}, best val_mAP={best_val_map:.4f}")
                break

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print("Training time", total_time)

    # ============ 最终测试 ============
    best_path = os.path.join(args.output_dir, "best_valid.pth")
    if os.path.exists(best_path):
        print("\n=== 最终测试 (best val model) ===")
        config["model_path"] = best_path
        mAP, mAP50 = test(args, config)
        with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
            f.write(f"\n=== Final test ===\nmAP: {mAP:.4f}\nmAP@0.5: {mAP50:.4f}\n")


if __name__ == "__main__":
    from ruamel.yaml import YAML
    yaml = YAML(typ='safe')

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rsna_det.yaml")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--data_pct", type=float, default=None)
    parser.add_argument("--pretrain", default=None, help="覆盖预训练权重路径 (消融用)")
    parser.add_argument("--config_path", default=None, help="覆盖预训练 resolved_config.json 路径 (消融用)")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.load(f)
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.data_pct is not None:
        config["data_pct"] = args.data_pct
    if args.pretrain is not None:
        config["pretrain"] = args.pretrain
    if args.config_path is not None:
        config["config_path"] = args.config_path

    if not args.output_dir:
        pct_str = int(config["data_pct"] * 100)
        args.output_dir = f"outputs/{config['dataset']}_det_deit_{pct_str}pct"
    print("Output dir:", args.output_dir)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    with open(os.path.join(args.output_dir, "config.yaml"), "w") as f:
        yaml.dump(config, f)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    main(args, config)
