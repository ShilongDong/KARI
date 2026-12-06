"""把 puberty (性早熟手部X光) 数据集转成分类 CSV (train/val/test)。

数据结构:
    {root}/{就诊号}/DR.jpg  或  DR.png   (每个病人一张手部X光)
标签来源:
    puberty_processed.xlsx, 列 '就诊号' (病人ID) + 'label' (0/1 二分类)

输出 CSV 列: img_path, label
    img_path: 相对 root 的路径, 如 'M009072119/DR.png'
    label:    0 (非性早熟) / 1 (性早熟)

划分: 分层 (按 label) train 70% / val 15% / test 15%, 固定 seed。

用法:
    python gen_puberty_csv.py \
        --data_root /mnt/data/download/puberty_dataset \
        --xlsx /mnt/data/download/puberty_dataset/puberty_processed.xlsx \
        --out /mnt/data/MedCLIP_MGCA/KARI/data/puberty
"""
import argparse
import os

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


def find_image(patient_dir):
    """在病人文件夹里找 DR.jpg / DR.png (大小写兼容), 返回文件名或 None。"""
    if not os.path.isdir(patient_dir):
        return None
    for f in os.listdir(patient_dir):
        if f.upper().endswith((".JPG", ".JPEG", ".PNG")):
            return f
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="puberty 数据集根目录 (含各病人文件夹)")
    ap.add_argument("--xlsx", required=True, help="puberty_processed.xlsx 路径")
    ap.add_argument("--out", required=True, help="输出 csv 目录")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    df = pd.read_excel(args.xlsx)
    df = df[["就诊号", "label"]].dropna(subset=["就诊号", "label"])
    df["就诊号"] = df["就诊号"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)

    rows = []
    missing = 0
    for r in df.itertuples():
        pid = r.就诊号
        pdir = os.path.join(args.data_root, pid)
        img = find_image(pdir)
        if img is None:
            missing += 1
            continue
        rows.append({"img_path": f"{pid}/{img}", "label": int(r.label)})

    data = pd.DataFrame(rows)
    print(f"Total in xlsx: {len(df)}, matched with image: {len(data)}, missing image: {missing}")
    print("Label distribution:", data["label"].value_counts().to_dict())

    # 分层划分: 先切出 test 15%, 再从剩余切 val (15/85)
    train_val, test = train_test_split(
        data, test_size=0.15, random_state=SEED, stratify=data["label"])
    train, val = train_test_split(
        train_val, test_size=0.15 / 0.85, random_state=SEED, stratify=train_val["label"])

    for name, d in [("train", train), ("val", val), ("test", test)]:
        d.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
        pos = int((d["label"] == 1).sum())
        print(f"{name}: {len(d)} (pos={pos}, neg={len(d)-pos})")
    print("Saved to", args.out)


if __name__ == "__main__":
    main()
