"""
分割任务数据集。
使用 albumentations 做图像-mask 联合增强。
支持 SIIM（PNG mask）和 COVID-19 Rural（真实像素 mask）。
"""
import numpy as np
import pandas as pd
import PIL
import torch
from torch.utils.data import Dataset
from PIL import Image
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2

np.random.seed(98)


class SIIM_ACR_Seg_Dataset(Dataset):
    """SIIM-ACR 气胸分割数据集。

    使用预处理好的 PNG 图像和 PNG mask。
    CSV 格式：ImageId, EncodedPixels
    目录结构：
        {root}/png_images/{ImageId}.png
        {root}/png_masks/{ImageId}.png
    """

    def __init__(self, csv_path, root='', is_train=False, pct=0.01):
        data_info = pd.read_csv(csv_path)
        if is_train:
            print("Fine-tune on ", 100 * pct, "%")
            total_len = int(pct * len(data_info))
            choice_list = np.random.choice(
                range(len(data_info)), size=total_len, replace=False
            )
            self.img_path_list = np.asarray(data_info.iloc[:, 0])[choice_list]
        else:
            self.img_path_list = np.asarray(data_info.iloc[:, 0])

        self.img_root = f'{root}/png_images/'
        self.seg_root = f'{root}/png_masks/'

        if is_train:
            self.aug = A.Compose([
                A.RandomResizedCrop(
                    size=(224, 224), scale=(0.2, 1.0),
                    interpolation=Image.BICUBIC, p=1.0
                ),
                A.HorizontalFlip(p=0.5),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
        else:
            self.aug = A.Compose([
                A.Resize(height=224, width=224),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])

    def __getitem__(self, index):
        img_path = self.img_root + self.img_path_list[index] + '.png'
        seg_path = self.seg_root + self.img_path_list[index] + '.png'

        img = np.array(PIL.Image.open(img_path).convert('RGB'))
        seg_map = np.array(PIL.Image.open(seg_path))[:, :, np.newaxis].astype(np.float32)

        augmented = self.aug(image=img, mask=seg_map)
        image, seg_map = augmented['image'], augmented['mask']
        seg_map = seg_map.permute(2, 0, 1)  # [1, H, W]
        seg_map = (seg_map > 0).type(torch.int)

        class_label = np.array([int(torch.sum(seg_map) > 0)])
        return {
            "image": image,
            "label": class_label,
            "seg_map": seg_map
        }

    def __len__(self):
        return len(self.img_path_list)


class COVID_Rural_Seg_Dataset(Dataset):
    """COVID-19 Rural opacity 分割数据集 (真实像素级 mask)。

    数据来自 opacity_segmentation_covid_chest_X_ray ,
    目录结构:
        {root}/jpgs/{image_id}.jpg
        {root}/pngs_masks/{image_id}.png
    CSV (固定数据划分) 仅一列 (filepath/image_id), 存不带后缀的 image_id。

    与 SIIM 一致: 图像-mask 联合增强, mask 二值化, 返回 image/seg_map/label。
    """

    def __init__(self, csv_path, root='', is_train=False, pct=0.01):
        data_info = pd.read_csv(csv_path)
        ids = np.asarray(data_info.iloc[:, 0]).astype(str)
        if is_train:
            print("Fine-tune on ", 100 * pct, "%")
            total_len = max(1, int(pct * len(ids)))
            choice_list = np.random.choice(
                range(len(ids)), size=total_len, replace=False
            )
            self.img_path_list = ids[choice_list]
        else:
            self.img_path_list = ids

        self.img_root = f'{root}/jpgs/'
        self.seg_root = f'{root}/pngs_masks/'

        if is_train:
            self.aug = A.Compose([
                A.RandomResizedCrop(
                    size=(224, 224), scale=(0.2, 1.0),
                    interpolation=Image.BICUBIC, p=1.0
                ),
                A.HorizontalFlip(p=0.5),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
        else:
            self.aug = A.Compose([
                A.Resize(height=224, width=224),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])

    def __getitem__(self, index):
        name = self.img_path_list[index]
        img_path = self.img_root + name + '.jpg'
        seg_path = self.seg_root + name + '.png'

        img = np.array(PIL.Image.open(img_path).convert('RGB'))
        seg_map = np.array(PIL.Image.open(seg_path).convert('L'))[:, :, np.newaxis].astype(np.float32)

        augmented = self.aug(image=img, mask=seg_map)
        image, seg_map = augmented['image'], augmented['mask']
        seg_map = seg_map.permute(2, 0, 1)  # [1, H, W]
        seg_map = (seg_map > 0).type(torch.int)

        class_label = np.array([int(torch.sum(seg_map) > 0)])
        return {
            "image": image,
            "label": class_label,
            "seg_map": seg_map
        }

    def __len__(self):
        return len(self.img_path_list)
