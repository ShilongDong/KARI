"""
下游分类测试脚本。
加载最优模型，评估 AUC、F1、Accuracy。
"""
import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, accuracy_score

# 添加项目根目录到 sys.path（用于导入 kari_repro）
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from models.deit_ft import DeiT_ft
from dataset.dataset import RSNA2018_Dataset, SIIM_ACR_Dataset, CovidCXR2_Dataset, Chestxray14_Dataset


RSNA_CLASS_NAMES = ["Pneumonia"]
SIIM_CLASS_NAMES = ["Pneumothorax"]
COVID_CLASS_NAMES = ["COVID-19"]
XRAY14_CLASS_NAMES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia"
]
# 注：Fibrosis 在预处理词汇中映射为 tail_abnorm_obs


def compute_AUCs(gt, pred, n_class):
    AUROCs = []
    gt_np = gt.cpu().numpy()
    pred_np = pred.cpu().numpy()
    for i in range(n_class):
        AUROCs.append(roc_auc_score(gt_np[:, i], pred_np[:, i]))
    return AUROCs


def test(args, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Total CUDA devices: ", torch.cuda.device_count())
    torch.set_default_tensor_type("torch.FloatTensor")

    num_classes = config["num_classes"]
    print("Number of classes ", num_classes)

    # 数据集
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
    test_dataset = DatasetClass(config["test_file"], root=data_root, is_train=False)
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=config["test_batch_size"],
        num_workers=4,
        pin_memory=True,
        sampler=None,
        shuffle=False,
        collate_fn=None,
        drop_last=False,
    )

    # 模型
    model = DeiT_ft(
        out_size=num_classes,
        config_path=config.get("config_path"),
    )
    model = nn.DataParallel(
        model, device_ids=[i for i in range(torch.cuda.device_count())]
    )
    model = model.to(device)

    print("Load model from checkpoint:", config["model_path"])
    checkpoint = torch.load(config["model_path"], map_location="cpu")
    state_dict = checkpoint["model"]
    model.load_state_dict(state_dict)

    # 评估
    gt = torch.FloatTensor().cuda()
    pred = torch.FloatTensor().cuda()

    print("Start testing")
    model.eval()
    for i, sample in enumerate(test_dataloader):
        image = sample["image"]
        label = sample["label"].float().to(device)
        gt = torch.cat((gt, label), 0)
        input_image = image.to(device, non_blocking=True)
        with torch.no_grad():
            pred_class = model(input_image)
            pred_class = torch.sigmoid(pred_class)
            pred = torch.cat((pred, pred_class), 0)

    AUROCs = compute_AUCs(gt, pred, num_classes)
    AUROC_avg = np.array(AUROCs).mean()

    gt_np = gt[:, 0].cpu().numpy()
    pred_np = pred[:, 0].cpu().numpy()
    precision, recall, thresholds = precision_recall_curve(gt_np, pred_np)
    numerator = 2 * recall * precision
    denom = recall + precision
    f1_scores = np.divide(
        numerator, denom, out=np.zeros_like(denom), where=(denom != 0)
    )
    max_f1 = np.max(f1_scores)
    max_f1_thresh = thresholds[np.argmax(f1_scores)]
    acc = accuracy_score(gt_np, pred_np > max_f1_thresh)

    print("The max f1 is", max_f1)
    print("The accuracy is", acc)
    print("The average AUROC is {AUROC_avg:.3f}".format(AUROC_avg=AUROC_avg))
    dataset_name_ = config.get("dataset", "rsna")
    if dataset_name_ == "siim":
        class_names = SIIM_CLASS_NAMES
    elif dataset_name_ == "covid":
        class_names = COVID_CLASS_NAMES
    elif dataset_name_ == "xray14":
        class_names = XRAY14_CLASS_NAMES
    else:
        class_names = RSNA_CLASS_NAMES
    for i in range(num_classes):
        print(f"The AUROC of {class_names[i]} is {AUROCs[i]}")
    return AUROC_avg, max_f1, acc


if __name__ == "__main__":
    from ruamel.yaml import YAML
    yaml = YAML(typ='safe')

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rsna.yaml")
    parser.add_argument("--model_path", default="", help="Path to best_valid.pth")
    parser.add_argument("--gpu", type=str, default="0", help="gpu")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.load(f)
    if args.model_path:
        config["model_path"] = args.model_path

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    torch.cuda.current_device()
    torch.cuda._initialized = True

    test(args, config)
