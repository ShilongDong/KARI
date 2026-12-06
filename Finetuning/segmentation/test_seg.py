"""
下游分割测试脚本。

用法:
    python test_seg.py --config configs/siim_seg.yaml --model_path outputs/.../best_valid.pth
"""
import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# 添加项目根目录到 sys.path（用于导入 kari_repro）
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from models.deit_unet import DeiT_UNet
from dataset.dataset import SIIM_ACR_Seg_Dataset, COVID_Rural_Seg_Dataset
from metric import mIoU, dice


def test(args, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Total CUDA devices: ", torch.cuda.device_count())
    torch.set_default_tensor_type("torch.FloatTensor")

    # ============ 数据集 ============
    data_root = config.get("data_root", config.get("root", ""))
    dataset_name = config.get("dataset", "siim")
    if dataset_name in ("covid", "covid-r", "covid_rural"):
        DatasetClass = COVID_Rural_Seg_Dataset
    else:
        DatasetClass = SIIM_ACR_Seg_Dataset

    test_dataset = DatasetClass(config["test_file"], root=data_root, is_train=False)
    print("Test on ", len(test_dataset), " samples")
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=config.get("test_batch_size", config["batch_size"]),
        num_workers=4,
        pin_memory=True,
        sampler=None,
        shuffle=False,
        collate_fn=None,
        drop_last=False,
    )

    # ============ 模型 ============
    model = DeiT_UNet(
        out_size=config.get("num_classes", 1),
        pretrain_path=config.get("pretrain"),
        config_path=config.get("config_path"),
    )
    model = nn.DataParallel(
        model, device_ids=[i for i in range(torch.cuda.device_count())]
    )
    model = model.to(device)

    # 加载训练好的权重
    print("Load model from checkpoint:", config["model_path"])
    checkpoint = torch.load(config["model_path"], map_location="cpu")
    state_dict = checkpoint["model"]
    model.load_state_dict(state_dict)

    # ============ 测试 ============
    gt = torch.FloatTensor().cuda()
    pred = torch.FloatTensor().cuda()

    print("Start testing")
    model.eval()
    for i, sample in enumerate(test_dataloader):
        image = sample["image"]
        mask = sample["seg_map"].float().to(device)
        gt = torch.cat((gt, mask), 0)
        input_image = image.to(device, non_blocking=True)
        with torch.no_grad():
            pred_mask = model(input_image)
            pred_mask = torch.sigmoid(pred_mask)
            pred = torch.cat((pred, pred_mask), 0)

    dice_score, dice_neg, dice_pos, num_neg, num_pos = dice(pred, gt)
    IoU_score = mIoU(pred, gt)
    print(f"Dice score is {dice_score:.4f}")
    print(f"IoU score is {IoU_score:.4f}")
    print(f"  dice_pos={dice_pos:.4f}, dice_neg={dice_neg:.4f}, num_pos={num_pos}, num_neg={num_neg}")
    return dice_score, IoU_score


if __name__ == "__main__":
    from ruamel.yaml import YAML
    yaml = YAML(typ='safe')

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/siim_seg.yaml")
    parser.add_argument("--model_path", default="")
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
