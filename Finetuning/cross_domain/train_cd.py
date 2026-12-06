"""跨域迁移泛化性实验 训练脚本 (性早熟手部X光二分类)。

复用分类任务的 DeiT_ft / utils / scheduler / optim, 仅替换数据集。
任务为单标签二分类, 用 BCEWithLogitsLoss + AUC, 与分类下游一致。

用法:
    python train_cd.py --config configs/puberty.yaml --gpu 0
    # 消融/对比时换预训练权重:
    python train_cd.py --config configs/puberty.yaml \
        --pretrain  /path/to/last.ckpt \
        --config_path /path/to/resolved_config.json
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
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

# 项目根 (导入 kari_repro)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
# 分类目录 (复用 utils / scheduler / optim / models)
CLS_DIR = os.path.join(os.path.dirname(__file__), "..", "classification")
sys.path.insert(0, CLS_DIR)
# cross_domain 自身目录放最前, 保证 dataset 用本目录的 (含 Puberty_Dataset)
sys.path.insert(0, os.path.dirname(__file__))

import utils
from models.deit_ft import DeiT_ft
from scheduler import create_scheduler
from optim import create_optimizer
from dataset.dataset import Puberty_Dataset


def compute_metrics(gt, pred, num_classes):
    """返回 (AUROC, Accuracy, macro_F1)。
    二分类: gt [N,1], pred [N,1] 概率; 多分类: gt [N], pred [N,C] 概率。"""
    if num_classes == 1:
        y_true = gt[:, 0].astype(int)
        y_prob = pred[:, 0]
        auc = roc_auc_score(y_true, y_prob)
        y_pred = (y_prob > 0.5).astype(int)
    else:
        y_true = gt.astype(int)
        auc = roc_auc_score(y_true, pred, multi_class="ovr", average="macro")
        y_pred = pred.argmax(1)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    return float(auc), float(acc), float(f1)


def train_one_epoch(model, loader, optimizer, criterion, device, num_classes):
    model.train()
    losses = []
    for sample in loader:
        image = sample["image"].to(device, non_blocking=True)
        if num_classes == 1:
            label = sample["label"].float().to(device)        # [B,1] BCE
        else:
            label = sample["label"].squeeze(-1).long().to(device)  # [B] CE
        optimizer.zero_grad()
        pred = model(image)
        loss = criterion(pred, label)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    """返回 (AUROC, Accuracy, macro_F1)。"""
    model.eval()
    gts, preds = [], []
    for sample in loader:
        image = sample["image"].to(device, non_blocking=True)
        logits = model(image)
        if num_classes == 1:
            gts.append(sample["label"].float().numpy())           # [B,1]
            preds.append(torch.sigmoid(logits).cpu().numpy())     # [B,1]
        else:
            gts.append(sample["label"].squeeze(-1).numpy())       # [B]
            preds.append(torch.softmax(logits, dim=1).cpu().numpy())  # [B,C]
    gt = np.concatenate(gts, 0)
    pred = np.concatenate(preds, 0)
    return compute_metrics(gt, pred, num_classes)


def main(args, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = config.get("num_classes", 1)
    data_root = config.get("data_root", "")
    max_epoch = config["schedular"]["epochs"]

    train_ds = Puberty_Dataset(config["train_file"], root=data_root,
                               is_train=True, pct=config.get("data_pct", 1.0))
    val_ds = Puberty_Dataset(config["valid_file"], root=data_root, is_train=False)
    test_ds = Puberty_Dataset(config["test_file"], root=data_root, is_train=False)
    print("Train/Val/Test:", len(train_ds), len(val_ds), len(test_ds))

    train_loader = DataLoader(train_ds, batch_size=config["batch_size"],
                              num_workers=4, pin_memory=True, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=config.get("test_batch_size", 64),
                            num_workers=4, pin_memory=True, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config.get("test_batch_size", 64),
                             num_workers=4, pin_memory=True, shuffle=False)

    model = DeiT_ft(out_size=num_classes,
                    pretrain_path=config.get("pretrain"),
                    config_path=config.get("config_path"))
    model = model.to(device)

    # 加载 KARI 预训练 backbone 权重 (img_encoder.* -> backbone.*)
    if config.get("pretrain"):
        ckpt = torch.load(config["pretrain"], map_location="cpu", weights_only=False)
        state_dict = ckpt.get("state_dict", ckpt)
        prefix = "img_encoder."
        enc = {f"backbone.{k[len(prefix):]}": v for k, v in state_dict.items()
               if k.startswith(prefix)}
        md = model.state_dict()
        matched = {k: v for k, v in enc.items() if k in md}
        md.update(matched)
        model.load_state_dict(md)
        print(f"Loaded pretrained img_encoder: {len(matched)}/{len(enc)} keys matched")

    arg_opt = utils.AttrDict(config["optimizer"])
    optimizer = create_optimizer(arg_opt, model)
    arg_sche = utils.AttrDict(config["schedular"])
    lr_scheduler, _ = create_scheduler(arg_sche, optimizer)
    # 二分类 (num_classes=1) 用 BCE; 多分类用 CrossEntropy
    criterion = nn.BCEWithLogitsLoss() if num_classes == 1 else nn.CrossEntropyLoss()

    best_val_auc = 0.0
    best_path = os.path.join(args.output_dir, "best_valid.pth")
    for epoch in range(max_epoch):
        if epoch > 0:
            lr_scheduler.step(epoch + config["schedular"]["warmup_epochs"])
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, num_classes)
        val_auc, val_acc, val_f1 = evaluate(model, val_loader, device, num_classes)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} "
              f"val_AUC={val_auc:.4f} val_Acc={val_acc:.4f} val_F1={val_f1:.4f}")
        with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
            f.write(json.dumps({"epoch": epoch, "train_loss": train_loss,
                                "val_auc": val_auc, "val_acc": val_acc, "val_f1": val_f1}) + "\n")
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": config}, best_path)

    # 最终测试: 用 best val 权重
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        test_auc, test_acc, test_f1 = evaluate(model, test_loader, device, num_classes)
        print(f"\n=== Final test (best val model) === "
              f"AUROC: {test_auc:.4f}  Accuracy: {test_acc:.4f}  macroF1: {test_f1:.4f}")
        with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
            f.write(f"\n=== Final test ===\n")
            f.write(f"AUROC: {test_auc:.4f}\nAccuracy: {test_acc:.4f}\nmacro_F1: {test_f1:.4f}\n")
            f.write(f"best_val_AUROC: {best_val_auc:.4f}\n")


if __name__ == "__main__":
    from ruamel.yaml import YAML
    yaml = YAML(typ='safe')

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/puberty.yaml")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--data_pct", type=float, default=None)
    parser.add_argument("--pretrain", default=None, help="覆盖预训练权重路径 (对比/消融用)")
    parser.add_argument("--config_path", default=None, help="覆盖预训练 resolved_config.json 路径")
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
        ds_name = config.get("dataset", "cross_domain")
        args.output_dir = f"outputs/{ds_name}_cross_domain"
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    print("Output dir:", args.output_dir)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    main(args, config)
