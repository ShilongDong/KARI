"""目标检测数据集 (RSNA 肺炎 bbox 检测)。

复用你分割任务的 CSV 划分 (boxes_x: 'x;y;w;h' 多框用 | 分隔, classes_x: 0/1),
但输出 YOLO 格式标签:
    labels: [max_objects, 5] = (cls, cx, cy, w, h), 全部归一化到 [0,1], 不足补 0。
图像: DCM → RGB → resize 224, ImageNet 归一化。
"""
import numpy as np
import pandas as pd
import PIL
import torch
from torch.utils.data import Dataset
from PIL import Image
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2
import pydicom
from skimage import exposure

np.random.seed(98)


class RSNA2018_Det_Dataset(Dataset):
    def __init__(self, csv_path, root='', is_train=False, pct=1.0,
                 imsize=224, max_objects=10):
        data_info = pd.read_csv(csv_path)
        self.root = root
        self.imsize = imsize
        self.max_objects = max_objects

        self.img_path_list = np.asarray(data_info["img_path"])
        cls_col = "classes_x" if "classes_x" in data_info.columns else "classes"
        self.class_list = np.asarray(data_info[cls_col])
        bbox_col = "boxes_x" if "boxes_x" in data_info.columns else "boxes"
        self.bbox = np.asarray(data_info[bbox_col])

        if is_train:
            print("Fine-tune on ", 100 * pct, "%")
            n_total = self.img_path_list.shape[0]
            total_len = int(pct * n_total)
            choice_list = np.random.choice(range(n_total), size=total_len, replace=False)
            self.img_path_list = self.img_path_list[choice_list]
            self.class_list = self.class_list[choice_list]
            self.bbox = self.bbox[choice_list]

        if is_train:
            self.aug = A.Compose([
                A.Resize(height=imsize, width=imsize),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            self.aug = A.Compose([
                A.Resize(height=imsize, width=imsize),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])

    def __len__(self):
        return len(self.img_path_list)

    def read_dcm(self, dcm_path):
        dcm_data = pydicom.dcmread(dcm_path)
        img = dcm_data.pixel_array.astype(float) / 255.
        img = exposure.equalize_hist(img)
        img = (255 * img).astype(np.uint8)
        img = PIL.Image.fromarray(img).convert('RGB')
        return img

    def __getitem__(self, index):
        img_path = self.root + self.img_path_list[index]
        class_label = int(self.class_list[index])

        img = self.read_dcm(img_path)
        img = np.array(img)
        h, w, _ = img.shape  # DCM 原始尺寸 (通常 1024)

        augmented = self.aug(image=img)
        image = augmented["image"]

        # 构造 YOLO 标签: (cls, cx, cy, bw, bh) 归一化
        labels = np.zeros((self.max_objects, 5), dtype=np.float32)
        if class_label == 1:
            boxes = str(self.bbox[index]).split('|')
            n = 0
            for box in boxes:
                if n >= self.max_objects:
                    break
                cc = box.split(';')
                if len(cc) < 4:
                    continue
                x, y, bw, bh = float(cc[0]), float(cc[1]), float(cc[2]), float(cc[3])
                cx = (x + bw / 2.) / w
                cy = (y + bh / 2.) / h
                nw = bw / w
                nh = bh / h
                labels[n] = [0, cx, cy, nw, nh]  # 单类别, cls=0
                n += 1

        return {
            "imgs": image,
            "labels": torch.from_numpy(labels),
        }


# ChestX-Det10 的 10 个类别 (固定顺序, 与 test_det 评测一致)
CHESTXDET10_CLASSES = [
    'Atelectasis', 'Calcification', 'Consolidation', 'Effusion', 'Emphysema',
    'Fibrosis', 'Fracture', 'Mass', 'Nodule', 'Pneumothorax',
]
CHESTXDET10_CLS2ID = {name: i for i, name in enumerate(CHESTXDET10_CLASSES)}


class ChestXDet10_Det_Dataset(Dataset):
    """ChestX-Det10 多类病灶检测数据集 (10 类)。

    原生 JSON 格式 (官方划分): 列表, 每项
        {"file_name": "36204.png", "syms": ["Nodule", ...],
         "boxes": [[x1, y1, x2, y2], ...]}
    其中 boxes 为绝对像素坐标 (左上+右下), syms 与 boxes 一一对应。
    无病灶图 syms/boxes 均为空列表。

    图像: PNG → RGB → resize, ImageNet 归一化。
    标签: [max_objects, 5] = (cls_id, cx, cy, w, h) 归一化到 [0,1], 不足补 0。

    目录结构:
        {root}/train.json, {root}/train_data/*.png
        {root}/test.json,  {root}/test_data/*.png
    """

    def __init__(self, json_path, root='', is_train=False, pct=1.0,
                 imsize=224, max_objects=20):
        import json
        self.root = root
        self.imsize = imsize
        self.max_objects = max_objects
        self.img_dir = f'{root}/train_data/' if is_train else f'{root}/test_data/'

        with open(json_path, 'r') as f:
            data = json.load(f)
        self.samples = data

        if is_train:
            print("Fine-tune on ", 100 * pct, "%")
            n_total = len(self.samples)
            total_len = int(pct * n_total)
            choice_list = np.random.choice(range(n_total), size=total_len, replace=False)
            self.samples = [self.samples[i] for i in choice_list]

        self.aug = A.Compose([
            A.Resize(height=imsize, width=imsize),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        entry = self.samples[index]
        img_path = self.img_dir + entry["file_name"]

        img = np.array(Image.open(img_path).convert('RGB'))
        h, w, _ = img.shape  # PNG 原始尺寸 (多为 1024)

        augmented = self.aug(image=img)
        image = augmented["image"]

        labels = np.zeros((self.max_objects, 5), dtype=np.float32)
        n = 0
        for sym, box in zip(entry["syms"], entry["boxes"]):
            if n >= self.max_objects:
                break
            if sym not in CHESTXDET10_CLS2ID:
                continue
            cls_id = CHESTXDET10_CLS2ID[sym]
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 0 or bh <= 0:
                continue
            cx = (x1 + bw / 2.) / w
            cy = (y1 + bh / 2.) / h
            nw = bw / w
            nh = bh / h
            labels[n] = [cls_id, cx, cy, nw, nh]
            n += 1

        return {
            "imgs": image,
            "labels": torch.from_numpy(labels),
        }
