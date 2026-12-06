"""
从 md.ai 官方标注 JSON 生成 RSNA 肺炎检测数据集的 train/val/test CSV。
生成 RSNA Pneumonia 分类与检测使用的数据格式和固定划分。

用法:
    python preprocess/split_rsna.py

输入:
    E:\dataset\RSNA\pneumonia-challenge-annotations-adjudicated-kaggle_2018.json
    DCM 图像目录: E:\dataset\RSNA\mdai_rsna_project_x9N20BZa_images_2018-07-20-153330/

输出:
#     E:\MedCLIP_MGCA\KARI\data\rsna\train.csv
#     E:\MedCLIP_MGCA\KARI\data\rsna\val.csv
#     E:\MedCLIP_MGCA\KARI\data\rsna\test.csv
# 
# CSV 格式:
#     train/val: ID_x, img_path, boxes_x, classes_x, ID_y, boxes_y, classes_y
#     test:      ID, img_path, boxes, classes
#     其中 classes=1 表示 Lung Opacity（肺炎阳性），classes=0 表示阴性。
#     img_path 为相对于 data_root 的 DCM 路径。
# 
# JSON 标注结构:
#     - datasets[0].studies: 30,000 个 study (每个对应一张胸片)
#     - datasets[0].annotations: 标注列表，每条包含 StudyInstanceUID, labelId, data(bbox) 等
#     - labelGroups 中 "Calculated" 组:
#         L_v8n = Lung Opacity (阳性)
#         L_yd0 = No Lung Opacity / Not Normal (阴性)
#         L_o8w = Normal (阴性)
#     - bbox 格式: data = {x, y, width, height}
# """
# 
# import os
# import json
# import pandas as pd
# import numpy as np
# from collections import defaultdict
# from sklearn.model_selection import train_test_split
# 
# # ======================== Config ========================
# ANNOTATION_JSON = r"E:\dataset\RSNA\pneumonia-challenge-annotations-adjudicated-kaggle_2018.json"
# OUTPUT_DIR = r"E:\MedCLIP_MGCA\KARI\data\rsna"
# DCM 图像文件夹名（相对于 data_root 的前缀）
IMG_DIR = "mdai_rsna_project_x9N20BZa_images_2018-07-20-153330"

# "Calculated" label group 中的 label ID
LABEL_OPACITY = "L_v8n"     # Lung Opacity → class 1
LABEL_NOT_NORMAL = "L_yd0"  # No Lung Opacity / Not Normal → class 0
LABEL_NORMAL = "L_o8w"      # Normal → class 0
CALC_LABELS = {LABEL_OPACITY, LABEL_NOT_NORMAL, LABEL_NORMAL}

# 固定划分比例： (19730/4933/5337 ≈ 65.8/16.4/17.8%)
TRAIN_RATIO = 0.658
VAL_RATIO = 0.164
TEST_RATIO = 0.178
RANDOM_SEED = 42
# ========================================================


def main():
    np.random.seed(RANDOM_SEED)

    # ---- 1. 解析 JSON ----
    print(f"Loading JSON: {ANNOTATION_JSON}")
    with open(ANNOTATION_JSON, "r") as f:
        data = json.load(f)

    studies = data["datasets"][0]["studies"]
    annotations = data["datasets"][0]["annotations"]
    print(f"Studies: {len(studies)}, Annotations: {len(annotations)}")

    # ---- 2. 构建 study → SOP/Series 映射 ----
    # 每个 study 只有一个 SOPInstanceUID（已验证）
    study_to_uids = {}
    for a in annotations:
        sid = a["StudyInstanceUID"]
        if sid not in study_to_uids and "SOPInstanceUID" in a and a["SOPInstanceUID"]:
            study_to_uids[sid] = {
                "SeriesInstanceUID": a["SeriesInstanceUID"],
                "SOPInstanceUID": a["SOPInstanceUID"],
            }

    # ---- 3. 从 Calculated group 提取分类和 bbox ----
    # 分类: 有 L_v8n → class 1，否则 class 0
    study_class = {}
    study_boxes = defaultdict(list)

    for a in annotations:
        if a["labelId"] not in CALC_LABELS:
            continue
        sid = a["StudyInstanceUID"]
        # Lung Opacity → class 1
        if a["labelId"] == LABEL_OPACITY:
            study_class[sid] = 1
            # 收集 bbox
            if a.get("data") is not None:
                d = a["data"]
                study_boxes[sid].append(
                    f"{d['x']};{d['y']};{d['width']};{d['height']}"
                )
        else:
            # 只有在还没标记为 1 时才设为 0
            if sid not in study_class:
                study_class[sid] = 0

    # ---- 4. 构建 DataFrame ----
    records = []
    for study in studies:
        sid = study["StudyInstanceUID"]
        if sid not in study_to_uids:
            continue
        uids = study_to_uids[sid]
        img_path = (
            f"{IMG_DIR}/{sid}/{uids['SeriesInstanceUID']}/{uids['SOPInstanceUID']}.dcm"
        )
        cls = study_class.get(sid, 0)
        boxes = "|".join(study_boxes[sid]) if sid in study_boxes else ""
        records.append({
            "ID": sid,
            "img_path": img_path,
            "boxes": boxes if boxes else np.nan,
            "classes": int(cls),
        })

    patient_df = pd.DataFrame(records)
    print(f"\nTotal images: {len(patient_df)}")
    print(f"  Positive (Lung Opacity): {(patient_df.classes == 1).sum()}")
    print(f"  Negative: {(patient_df.classes == 0).sum()}")

    # ---- 5. 分层划分 train/val/test ----
    train_df, temp_df = train_test_split(
        patient_df,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_SEED,
        stratify=patient_df["classes"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_SEED,
        stratify=temp_df["classes"],
    )

    print(f"\nSplit results:")
    for name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        pos = split_df.classes.sum()
        print(
            f"  {name:5s}: {len(split_df):6d} ({len(split_df)/len(patient_df)*100:.1f}%), "
            f"pos={pos}, neg={len(split_df)-pos}, ratio={pos/len(split_df)*100:.1f}%"
        )

    # ---- 6. 保存 CSV ----
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train_df.to_csv(os.path.join(OUTPUT_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(OUTPUT_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False)

    print(f"\nSaved to {OUTPUT_DIR}:")
    print(f"  train.csv  ({len(train_df)} rows)")
    print(f"  val.csv    ({len(val_df)} rows)")
    print(f"  test.csv   ({len(test_df)} rows)")


if __name__ == "__main__":
    main()
