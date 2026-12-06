"""把 BUSI (乳腺超声) 数据集转成分类 CSV (train/val/test)。

数据结构:
    {root}/benign/benign (1).png        + benign (1)_mask.png
    {root}/malignant/malignant (1).png  + ...
    {root}/normal/normal (1).png        + ...
分类任务: 3 类 (benign=0 / malignant=1 / normal=2)。
掩码 (*_mask*.png) 仅供分割用, 分类忽略。

输出 CSV 列: img_path, label
    img_path: 相对 root, 如 'benign/benign (1).png'
    label:    0 benign / 1 malignant / 2 normal

划分: 分层 train 70% / val 15% / test 15%, 固定 seed。

用法:
    python gen_busi_csv.py \
        --data_root /mnt/data/download/Dataset_BUSI \
        --out /mnt/data/MedCLIP_MGCA/KARI/data/busi
"""
import argparse
import os

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
CLASS_MAP = {"benign": 0, "malignant": 1, "normal": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="BUSI 根目录 (含 benign/malignant/normal)")
    ap.add_argument("--out", required=True, help="输出 csv 目录")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    rows = []
    for cls_name, label in CLASS_MAP.items():
        cls_dir = os.path.join(args.data_root, cls_name)
        if not os.path.isdir(cls_dir):
            print(f"WARNING: {cls_dir} not found, skip")
            continue
        for f in os.listdir(cls_dir):
            if not f.lower().endswith(".png"):
                continue
            if "_mask" in f.lower():   # 跳过掩码
                continue
            rows.append({"img_path": f"{cls_name}/{f}", "label": label})

    data = pd.DataFrame(rows)
    print(f"Total images (no mask): {len(data)}")
    print("Label distribution:", data["label"].value_counts().to_dict(),
          "(0=benign,1=malignant,2=normal)")

    train_val, test = train_test_split(
        data, test_size=0.15, random_state=SEED, stratify=data["label"])
    train, val = train_test_split(
        train_val, test_size=0.15 / 0.85, random_state=SEED, stratify=train_val["label"])

    for name, d in [("train", train), ("val", val), ("test", test)]:
        d.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
        dist = d["label"].value_counts().to_dict()
        print(f"{name}: {len(d)}  dist={dist}")
    print("Saved to", args.out)


if __name__ == "__main__":
    main()
