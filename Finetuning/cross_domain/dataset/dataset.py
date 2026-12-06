"""跨域迁移泛化性实验数据集: 性早熟手部 X 光二分类。

CSV (由 preprocess/gen_puberty_csv.py 生成):
    img_path, label
    img_path: 相对 root 的路径, 如 'M009072119/DR.png' (jpg/png 均可)
    label:    0 (非性早熟) / 1 (性早熟)

图像: jpg/png → RGB → resize 224 → ImageNet 归一化。
返回 dict {"image": tensor, "label": array}, 与分类任务对齐。
"""
import numpy as np
import pandas as pd
import PIL
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

from dataset.randaugment import RandomAugment

np.random.seed(98)


class Puberty_Dataset(Dataset):
    def __init__(self, csv_path, root='', is_train=False, pct=1.0):
        data_info = pd.read_csv(csv_path)
        self.root = root
        self.img_path_list = np.asarray(data_info["img_path"])
        self.class_list = np.asarray(data_info["label"]).astype(np.int64)

        if is_train:
            print("Fine-tune on ", 100 * pct, "%")
            n_total = self.img_path_list.shape[0]
            total_len = int(pct * n_total)
            choice_list = np.random.choice(
                range(n_total), size=total_len, replace=False
            )
            self.img_path_list = self.img_path_list[choice_list]
            self.class_list = self.class_list[choice_list]

        normalize = transforms.Normalize(
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        )
        if is_train:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(
                    224, scale=(0.2, 1.0), interpolation=Image.BICUBIC),
                transforms.RandomHorizontalFlip(),
                RandomAugment(
                    2, 7, isPIL=True,
                    augs=["Identity", "AutoContrast", "Equalize", "Brightness",
                          "Sharpness", "ShearX", "ShearY", "TranslateX",
                          "TranslateY", "Rotate"]),
                transforms.ToTensor(),
                normalize,
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize([224, 224]),
                transforms.ToTensor(),
                normalize,
            ])

    def __getitem__(self, index):
        img_path = f'{self.root}/{self.img_path_list[index]}'
        class_label = np.array([self.class_list[index]])
        img = PIL.Image.open(img_path).convert('RGB')
        image = self.transform(img)
        return {"image": image, "label": class_label}

    def __len__(self):
        return len(self.img_path_list)
