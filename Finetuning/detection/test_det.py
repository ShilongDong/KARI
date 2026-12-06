"""目标检测测试脚本: 计算 mAP。"""
import os
import sys

import torch
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from models.deit_yolo import build_detector
from utils.yolo_loss import YOLOLoss, non_max_suppression
from dataset.dataset import RSNA2018_Det_Dataset, ChestXDet10_Det_Dataset


def get_dataset_cls(config):
    """按 config['dataset'] 选择检测数据集类。"""
    name = str(config.get("dataset", "rsna")).lower()
    if name in ("chestxdet10", "chestxdet", "chestx-det10"):
        return ChestXDet10_Det_Dataset
    return RSNA2018_Det_Dataset


@torch.no_grad()
def evaluate(model, yolo_losses, data_loader, device, num_classes,
             conf_thres=0.5, nms_thres=0.5, iou_thres=None):
    if iou_thres is None:
        iou_thres = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]
    model.eval()
    metric = MeanAveragePrecision(iou_thresholds=iou_thres)

    for sample in data_loader:
        imgs = sample["imgs"].to(device)
        labels = sample["labels"].to(device)
        outputs = model(imgs)

        output_list = [yolo_losses[i](outputs[i]) for i in range(3)]
        output = torch.cat(output_list, 1)
        output = non_max_suppression(output, num_classes,
                                     conf_thres=conf_thres, nms_thres=nms_thres)

        # targets cxcywh(归一化) -> xyxy(像素)
        h, w = imgs.shape[2:]
        targets = labels.clone()
        targets[:, :, 1] = (labels[..., 1] - labels[..., 3] / 2) * w
        targets[:, :, 2] = (labels[..., 2] - labels[..., 4] / 2) * h
        targets[:, :, 3] = (labels[..., 1] + labels[..., 3] / 2) * w
        targets[:, :, 4] = (labels[..., 2] + labels[..., 4] / 2) * h

        preds, tgts = [], []
        for i in range(targets.shape[0]):
            target = targets[i]
            out = output[i]
            # 对齐 MGCA: 模型未预测出框 (out is None) 直接跳过
            if out is None:
                continue
            filtered = target[target[:, 3] > 0]
            if filtered.shape[0] == 0:
                continue
            tgts.append(dict(boxes=filtered[:, 1:], labels=filtered[:, 0].long()))
            preds.append(dict(boxes=out[:, :4], scores=out[:, 4],
                              labels=out[:, 6].long()))
        if len(preds) > 0:
            metric.update(preds, tgts)

    result = metric.compute()
    return result


def test(args, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = config.get("num_classes", 1)
    imsize = config.get("image_res", 224)

    model = build_detector(num_classes=num_classes, image_size=imsize,
                           config_path=config.get("config_path"))
    model = model.to(device)

    ckpt = torch.load(config["model_path"], map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    # 兼容可能存在的 DataParallel 'module.' 前缀
    state = {k[len("module."):] if k.startswith("module.") else k: v
             for k, v in state.items()}
    model.load_state_dict(state)

    yolo_losses = [YOLOLoss(model.anchors[i].tolist(), num_classes, (imsize, imsize))
                   for i in range(3)]

    test_dataset = get_dataset_cls(config)(
        config["test_file"], root=config.get("data_root", ""),
        is_train=False, imsize=imsize, max_objects=config.get("max_objects", 10))
    test_loader = DataLoader(test_dataset,
                             batch_size=config.get("test_batch_size", 32),
                             num_workers=4, pin_memory=True, shuffle=False)

    result = evaluate(model, yolo_losses, test_loader, device, num_classes,
                      conf_thres=config.get("conf_thres", 0.5),
                      nms_thres=config.get("nms_thres", 0.5))
    mAP = float(result["map"])
    mAP50 = float(result["map_50"])
    print(f"Test mAP={mAP:.4f}  mAP@0.5={mAP50:.4f}")
    return mAP, mAP50
