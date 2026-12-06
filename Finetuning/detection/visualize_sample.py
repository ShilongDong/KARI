"""可视化 RSNA 检测样本: 在胸片上画出 GT bounding box, 验证标注/解析是否正确。

用法:
    python visualize_sample.py --dcm <dcm路径> --csv data/rsna/train.csv [--out vis.png]
若不指定 --dcm, 默认从 csv 里找第一个阳性样本可视化。
"""
import argparse
import os

import numpy as np
import pandas as pd
import PIL.Image
import pydicom
from skimage import exposure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def read_dcm(dcm_path):
    dcm = pydicom.dcmread(dcm_path)
    img = dcm.pixel_array.astype(float) / 255.
    img = exposure.equalize_hist(img)
    img = (255 * img).astype(np.uint8)
    return np.array(PIL.Image.fromarray(img).convert("RGB"))


def find_row(df, dcm_path):
    """根据 dcm 路径里的关键 ID 在 csv 中匹配。"""
    key = os.path.basename(os.path.dirname(os.path.dirname(dcm_path)))  # ...114974
    # 退而求其次用文件名
    m = df[df["img_path"].str.contains(key, na=False)]
    return m.iloc[0] if len(m) > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dcm", default="")
    ap.add_argument("--csv", default="../../data/rsna/train.csv")
    ap.add_argument("--out", default="vis_sample.png")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    # 兼容两种列名: train/val 用 *_x 后缀, test 用无后缀
    cls_col = "classes_x" if "classes_x" in df.columns else "classes"
    box_col = "boxes_x" if "boxes_x" in df.columns else "boxes"

    if args.dcm:
        row = find_row(df, args.dcm)
        dcm_path = args.dcm
        if row is None:
            print("WARNING: csv 中未找到该 dcm, 仅显示图像无框")
    else:
        # 默认取第一个阳性样本
        pos = df[df[cls_col] == 1].iloc[0]
        row = pos
        print("未指定 --dcm, 取 csv 第一个阳性样本, 请确保能访问其 img_path")
        dcm_path = pos["img_path"]

    img = read_dcm(dcm_path)
    h, w, _ = img.shape
    print(f"image size: {w}x{h}")

    fig, ax = plt.subplots(1, figsize=(8, 8))
    ax.imshow(img, cmap="gray")

    if row is not None and row[cls_col] == 1 and not pd.isna(row[box_col]):
        boxes = str(row[box_col]).split("|")
        for box in boxes:
            cc = box.split(";")
            x, y, bw, bh = float(cc[0]), float(cc[1]), float(cc[2]), float(cc[3])
            rect = patches.Rectangle((x, y), bw, bh, linewidth=2,
                                     edgecolor="red", facecolor="none")
            ax.add_patch(rect)
            print(f"box: x={x} y={y} w={bw} h={bh}")
        ax.set_title(f"RSNA Pneumonia (positive, {len(boxes)} box)")
    else:
        ax.set_title("RSNA normal (no box)")

    ax.axis("off")
    plt.tight_layout()
    plt.savefig(args.out, dpi=120, bbox_inches="tight")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
