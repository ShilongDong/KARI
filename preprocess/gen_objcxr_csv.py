"""把 object-CXR 原始标注转成检测用 CSV (和 RSNA 同格式)。

object-CXR 原始 annotation 列格式 (多目标用 ';' 分隔):
    type x1 y1 x2 y2 ...   (空格分隔)
    type=0 矩形:  0 x1 y1 x2 y2
    type=1 椭圆:  1 x1 y1 x2 y2   (外接矩形)
    type=2 多边形: 2 x1 y1 x2 y2 ... (顶点序列, 数目可变)

统一转成轴对齐外接框 (顶点 min/max), 输出像素 [xmin, ymin, w, h]。
归一化留到 dataset 运行时按真实图像 h/w 做。

划分 (复刻 MGCA):
    官方 train.csv (8000) --train_test_split(0.1, seed=0)--> train(7200) / val(800)
    官方 dev.csv (1000) --> test

输出 CSV 列: img_path, classes, boxes
    img_path: 相对路径, 如 'train/00005.jpg' (test 用 'dev/08001.jpg')
    classes:  1 有异物 / 0 无
    boxes:    'x;y;w;h|x;y;w;h|...' (像素, xmin/ymin/w/h), 无则空

用法:
    python gen_objcxr_csv.py --src /mnt/data/MedCLIP_MGCA/object-CXR \
                             --out /mnt/data/MedCLIP_MGCA/KARI/data/objcxr
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

OBJECT_SEP = ";"
COORD_SEP = " "


def anno_to_bbox(anno):
    """单个目标标注 -> [xmin, ymin, w, h] (轴对齐外接框)。"""
    parts = anno.strip().split(COORD_SEP)
    coords = list(map(int, parts[1:]))  # 去掉 type 标记
    xs = coords[0::2]
    ys = coords[1::2]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    return [xmin, ymin, xmax - xmin, ymax - ymin]


def annotation_to_boxstr(annotation):
    """整条 annotation -> 'x;y;w;h|...' 字符串, classes。"""
    if annotation != annotation or not str(annotation).strip():  # NaN / 空
        return "", 0
    boxes = []
    for anno in str(annotation).split(OBJECT_SEP):
        if not anno.strip():
            continue
        x, y, w, h = anno_to_bbox(anno)
        if w <= 0 or h <= 0:
            continue
        boxes.append(f"{x};{y};{w};{h}")
    if not boxes:
        return "", 0
    return "|".join(boxes), 1


def build_rows(df, img_prefix):
    rows = []
    for r in df.itertuples():
        boxstr, cls = annotation_to_boxstr(r.annotation)
        rows.append({
            "img_path": f"{img_prefix}/{r.image_name}",
            "classes": cls,
            "boxes": boxstr,
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="object-CXR 根目录 (含 train.csv/dev.csv)")
    ap.add_argument("--out", required=True, help="输出 csv 目录")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    train_df = pd.read_csv(os.path.join(args.src, "train.csv"))
    dev_df = pd.read_csv(os.path.join(args.src, "dev.csv"))

    tr, va = train_test_split(train_df, test_size=0.1, random_state=0)

    build_rows(tr, "train").to_csv(os.path.join(args.out, "train.csv"), index=False)
    build_rows(va, "train").to_csv(os.path.join(args.out, "val.csv"), index=False)
    build_rows(dev_df, "dev").to_csv(os.path.join(args.out, "test.csv"), index=False)

    for name, d in [("train", tr), ("val", va), ("test", dev_df)]:
        pos = sum(1 for r in d.itertuples()
                  if annotation_to_boxstr(r.annotation)[1] == 1)
        print(f"{name}: {len(d)} samples, {pos} positive")
    print("Saved to", args.out)


if __name__ == "__main__":
    main()
