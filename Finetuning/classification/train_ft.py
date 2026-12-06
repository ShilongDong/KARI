"""
下游分类训练脚本。

用法:
    python train_ft.py --config configs/rsna.yaml

设计:
  - YAML 配置驱动所有超参数
  - 全参数微调: backbone + 分类头一起训练
  - BCEWithLogitsLoss
  - Cosine LR + warmup
  - val AUC 最优时保存模型并跑测试
"""
import argparse
import os
import sys
import numpy as np
import time
import datetime
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from sklearn.metrics import roc_auc_score

# 添加项目根目录到 sys.path（用于导入 kari_repro）
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import utils
from models.deit_ft import DeiT_ft
from test_ft import test
from dataset.dataset import RSNA2018_Dataset, SIIM_ACR_Dataset, CovidCXR2_Dataset, Chestxray14_Dataset
from scheduler import create_scheduler
from optim import create_optimizer


def compute_AUCs(gt, pred, n_class):
    AUROCs = []
    gt_np = gt.cpu().numpy()
    pred_np = pred.cpu().numpy()
    for i in range(n_class):
        AUROCs.append(roc_auc_score(gt_np[:, i], pred_np[:, i]))
    return AUROCs


def train(model, data_loader, optimizer, criterion, epoch, warmup_steps, device, scheduler, args, config, writer):
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=50, fmt="{value:.6f}"))
    metric_logger.add_meter("loss", utils.SmoothedValue(window_size=50, fmt="{value:.6f}"))
    metric_logger.update(loss=1.0)
    metric_logger.update(lr=scheduler._get_lr(epoch)[0])

    header = "Train Epoch: [{}]".format(epoch)
    print_freq = 50
    step_size = 100
    warmup_iterations = warmup_steps * step_size
    scalar_step = epoch * len(data_loader)

    for i, sample in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        image = sample["image"]
        label = sample["label"].float().to(device)
        input_image = image.to(device, non_blocking=True)

        optimizer.zero_grad()
        pred_class = model(input_image)

        loss = criterion(pred_class, label)
        loss.backward()
        optimizer.step()
        writer.add_scalar("loss/loss", loss, scalar_step)
        scalar_step += 1

        metric_logger.update(loss=loss.item())
        if epoch == 0 and i % step_size == 0 and i <= warmup_iterations:
            scheduler.step(i // step_size)
        metric_logger.update(lr=scheduler._get_lr(epoch)[0])

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger.global_avg())
    return {k: "{:.6f}".format(meter.global_avg) for k, meter in metric_logger.meters.items()}


def valid(model, data_loader, criterion, epoch, device, config, writer):
    model.eval()
    val_scalar_step = epoch * len(data_loader)
    val_losses = []
    gt = torch.FloatTensor().cuda()
    pred = torch.FloatTensor().cuda()

    for i, sample in enumerate(data_loader):
        image = sample["image"]
        label = sample["label"].float().to(device)
        gt = torch.cat((gt, label), 0)
        input_image = image.to(device, non_blocking=True)
        with torch.no_grad():
            pred_class = model(input_image)
            val_loss = criterion(pred_class, label)
            pred_class = torch.sigmoid(pred_class)
            pred = torch.cat((pred, pred_class), 0)
            val_losses.append(val_loss.item())
            writer.add_scalar("val_loss/loss", val_loss, val_scalar_step)
            val_scalar_step += 1

    AUROCs = compute_AUCs(gt, pred, config["num_classes"])
    AUROC_avg = np.array(AUROCs).mean()
    return AUROC_avg


def main(args, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Total CUDA devices: ", torch.cuda.device_count())
    torch.set_default_tensor_type("torch.FloatTensor")

    start_epoch = 0
    max_epoch = config["schedular"]["epochs"]
    warmup_steps = config["schedular"]["warmup_epochs"]

    num_classes = config["num_classes"]
    print("Number of classes:", num_classes)

    # ============ 数据集 ============
    print("Creating dataset")
    data_root = config.get("data_root", "")
    dataset_name = config.get("dataset", "rsna")
    if dataset_name == "siim":
        DatasetClass = SIIM_ACR_Dataset
    elif dataset_name == "covid":
        DatasetClass = CovidCXR2_Dataset
    elif dataset_name == "xray14":
        DatasetClass = Chestxray14_Dataset
    else:
        DatasetClass = RSNA2018_Dataset
    print(f"Using dataset: {dataset_name} -> {DatasetClass.__name__}")

    train_dataset = DatasetClass(
        config["train_file"], root=data_root, is_train=True, pct=config["data_pct"]
    )
    print("Number of training samples:", len(train_dataset))
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        num_workers=4,
        pin_memory=True,
        sampler=None,
        shuffle=True,
        collate_fn=None,
        drop_last=False,
    )

    val_dataset = DatasetClass(config["valid_file"], root=data_root, is_train=False)
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config.get("test_batch_size", config["batch_size"]),
        num_workers=4,
        pin_memory=True,
        sampler=None,
        shuffle=False,
        collate_fn=None,
        drop_last=False,
    )
    print("Length train dataloader:", len(train_dataloader))

    # ============ 模型 ============
    model = DeiT_ft(
        out_size=num_classes,
        pretrain_path=config.get("pretrain"),
        config_path=config.get("config_path"),
    )
    model = nn.DataParallel(
        model, device_ids=[i for i in range(torch.cuda.device_count())]
    )
    model = model.to(device)

    # ============ 优化器 & 调度器 ============
    arg_opt = utils.AttrDict(config["optimizer"])
    optimizer = create_optimizer(arg_opt, model)
    arg_sche = utils.AttrDict(config["schedular"])
    lr_scheduler, _ = create_scheduler(arg_sche, optimizer)

    criterion = nn.BCEWithLogitsLoss()

    # ============ 加载预训练权重 ============
    if config.get("pretrain"):
        # 从 KARIModule checkpoint 中提取 img_encoder 权重
        checkpoint = torch.load(config["pretrain"], map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint)

        prefix = "img_encoder."
        encoder_state = {
            f"module.backbone.{k[len(prefix):]}": v
            for k, v in state_dict.items()
            if k.startswith(prefix)
        }

        model_dict = model.state_dict()
        matched = {k: v for k, v in encoder_state.items() if k in model_dict}
        model_dict.update(matched)
        model.load_state_dict(model_dict)
        print(f"Loaded pretrained img_encoder: {len(matched)}/{len(encoder_state)} keys matched")

    # ============ 从中断点恢复 ============
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        state_dict = checkpoint["model"]
        optimizer.load_state_dict(checkpoint["optimizer"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        model.load_state_dict(state_dict)
        print("Resumed from checkpoint:", args.checkpoint)

    # ============ 训练 ============
    print("Start training")
    start_time = time.time()

    best_val_auc = 0.0
    writer = SummaryWriter(os.path.join(args.output_dir, "log"))
    for epoch in range(start_epoch, max_epoch):
        if epoch > 0:
            lr_scheduler.step(epoch + warmup_steps)

        train_stats = train(
            model, train_dataloader, optimizer, criterion,
            epoch, warmup_steps, device, lr_scheduler, args, config, writer,
        )

        for k, v in train_stats.items():
            train_loss_epoch = v
        writer.add_scalar("loss/train_loss_epoch", float(train_loss_epoch), epoch)
        writer.add_scalar("loss/learning_rate", lr_scheduler._get_lr(epoch)[0], epoch)

        val_auc = valid(model, val_dataloader, criterion, epoch, device, config, writer)
        writer.add_scalar("loss/val_auc_epoch", val_auc, epoch)
        print(f"  Epoch {epoch}: val_auc={val_auc:.4f}")

        if utils.is_main_process():
            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                "epoch": epoch,
                "val_auc": val_auc,
            }
            save_obj = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "config": config,
                "epoch": epoch,
            }
            torch.save(save_obj, os.path.join(args.output_dir, "checkpoint_state.pth"))

            with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
                f.write(json.dumps(log_stats) + "\n")

        if val_auc > best_val_auc:
            save_obj = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "config": config,
                "epoch": epoch,
            }
            torch.save(save_obj, os.path.join(args.output_dir, "best_valid.pth"))
            best_val_auc = val_auc
            args.model_path = os.path.join(args.output_dir, "best_valid.pth")
            config["model_path"] = args.model_path
            test_auc, test_f1, test_acc = test(args, config)
            with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
                f.write(f"The average AUROC is {test_auc:.4f}\n")
                f.write(f"The average F1 is {test_f1:.4f}\n")
                f.write(f"The average accuracy is {test_acc:.4f}\n")

        if epoch % 20 == 1 and epoch > 1:
            save_obj = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "config": config,
                "epoch": epoch,
            }
            torch.save(
                save_obj,
                os.path.join(args.output_dir, f"checkpoint_{epoch}.pth"),
            )

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print("Training time {}".format(total_time_str))

    # 训练结束后，用 best_valid.pth 跑最终测试
    best_path = os.path.join(args.output_dir, "best_valid.pth")
    if os.path.exists(best_path):
        print("\n" + "=" * 50)
        print("训练完成，使用 best_valid.pth 进行最终测试")
        print("=" * 50)
        args.model_path = best_path
        config["model_path"] = best_path
        test_auc, test_f1, test_acc = test(args, config)
        with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
            f.write(f"\n=== 最终测试 (best val model) ===\n")
            f.write(f"AUROC: {test_auc:.4f}\n")
            f.write(f"F1: {test_f1:.4f}\n")
            f.write(f"Accuracy: {test_acc:.4f}\n")


if __name__ == "__main__":
    from ruamel.yaml import YAML
    yaml = YAML(typ='safe')

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rsna.yaml")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--gpu", type=str, default="0", help="gpu")
    parser.add_argument("--batch_size", type=int, default=None, help="覆盖 yaml 中的 batch_size")
    parser.add_argument("--data_pct", type=float, default=None, help="训练数据比例, 如 0.01/0.1/1.0")
    parser.add_argument("--pretrain", default=None, help="覆盖预训练权重路径 (消融用)")
    parser.add_argument("--config_path", default=None, help="覆盖预训练 resolved_config.json 路径 (消融用)")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.load(f)

    # 命令行参数覆盖 yaml 配置
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.data_pct is not None:
        config["data_pct"] = args.data_pct
    if args.pretrain is not None:
        config["pretrain"] = args.pretrain
    if args.config_path is not None:
        config["config_path"] = args.config_path

    # 自动生成输出目录
    if not args.output_dir:
        pct_str = int(config["data_pct"] * 100)
        args.output_dir = f"outputs/{config['dataset']}_deit_ft_{pct_str}pct"
    print("Output dir:", args.output_dir)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    with open(os.path.join(args.output_dir, "config.yaml"), "w") as f:
        yaml.dump(config, f)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    torch.cuda.current_device()
    torch.cuda._initialized = True

    main(args, config)
