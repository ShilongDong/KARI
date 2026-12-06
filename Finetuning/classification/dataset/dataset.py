"""
RSNA 肺炎检测数据集（下游微调）。
采用统一的数据集格式，读取 DCM 文件，返回 dict {"image": tensor, "label": array}。
"""
import numpy as np
import pandas as pd
import PIL
import torch
import pydicom
from skimage import exposure
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from PIL import Image
from dataset.randaugment import RandomAugment

np.random.seed(98)


class RSNA2018_Dataset(Dataset):
    """RSNA 肺炎检测数据集。

    CSV 格式（固定数据划分）：
        ID_x, img_path, boxes_x, classes_x, ...
    其中 classes_x 为 0/1 二分类标签，img_path 为相对于 root 的 DCM 路径。
    """

    def __init__(self, csv_path, root='', is_train=False, pct=0.01):
        data_info = pd.read_csv(csv_path)
        self.root = root
        self.img_path_list = np.asarray(data_info["img_path"])
        # 兼容两种列名：train/val 使用 classes_x，test 使用 classes
        cls_col = "classes_x" if "classes_x" in data_info.columns else "classes"
        self.class_list = np.asarray(data_info[cls_col])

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
            self.transform = transforms.Compose(
                [
                    transforms.RandomResizedCrop(
                        224, scale=(0.2, 1.0), interpolation=Image.BICUBIC
                    ),
                    transforms.RandomHorizontalFlip(),
                    RandomAugment(
                        2,
                        7,
                        isPIL=True,
                        augs=[
                            "Identity",
                            "AutoContrast",
                            "Equalize",
                            "Brightness",
                            "Sharpness",
                            "ShearX",
                            "ShearY",
                            "TranslateX",
                            "TranslateY",
                            "Rotate",
                        ],
                    ),
                    transforms.ToTensor(),
                    normalize,
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize([224, 224]),
                    transforms.ToTensor(),
                    normalize,
                ]
            )

    def __getitem__(self, index):
        img_path = self.img_path_list[index]
        img_path = self.root + img_path
        class_label = np.array([self.class_list[index]])
        img = self.read_dcm(img_path)
        image = self.transform(img)
        return {"image": image, "label": class_label}

    def read_dcm(self, dcm_path):
        dcm_data = pydicom.dcmread(dcm_path)
        img = dcm_data.pixel_array.astype(float) / 255.
        img = exposure.equalize_hist(img)
        img = (255 * img).astype(np.uint8)
        img = PIL.Image.fromarray(img).convert('RGB')
        return img

    def __len__(self):
        return len(self.img_path_list)


class CovidCXR2_Dataset(Dataset):
    """COVIDx-CXR 分类数据集。

    CSV 格式（空格分隔，无表头）：
        id  image_path  class  source
    其中 class 为 'positive'/'negative'，image_path 为文件名。
    目录结构：{root}/{image_path}
    """

    def __init__(self, csv_path, root='', is_train=False, pct=0.01):
        data_info = pd.read_csv(
            csv_path, header=None,
            names=["id", "image_path", "class", "source"],
            delimiter=' ',
        )
        self.root = root
        self.img_path_list = np.asarray(data_info['image_path'])
        self.class_list = np.asarray(
            data_info['class'] == 'positive'
        ).astype(np.int8)

        if is_train:
            print("Fine-tune on ", 100 * pct, "%")
            total_len = int(pct * len(data_info))
            choice_list = np.random.choice(
                range(len(data_info)), size=total_len, replace=False
            )
            self.img_path_list = self.img_path_list[choice_list]
            self.class_list = self.class_list[choice_list]

        normalize = transforms.Normalize(
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        )
        if is_train:
            self.transform = transforms.Compose(
                [
                    transforms.RandomResizedCrop(
                        224, scale=(0.2, 1.0), interpolation=Image.BICUBIC
                    ),
                    transforms.RandomHorizontalFlip(),
                    RandomAugment(
                        2, 7, isPIL=True,
                        augs=[
                            "Identity", "AutoContrast", "Equalize",
                            "Brightness", "Sharpness", "ShearX",
                            "ShearY", "TranslateX", "TranslateY", "Rotate",
                        ],
                    ),
                    transforms.ToTensor(),
                    normalize,
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize([224, 224]),
                    transforms.ToTensor(),
                    normalize,
                ]
            )

    def __getitem__(self, index):
        img_path = f'{self.root}/{self.img_path_list[index]}'
        class_label = np.array([self.class_list[index]])
        img = PIL.Image.open(img_path).convert('RGB')
        image = self.transform(img)
        return {"image": image, "label": class_label}

    def __len__(self):
        return len(self.img_path_list)


class SIIM_ACR_Dataset(Dataset):
    """SIIM-ACR 气胸分类数据集。

    使用预处理好的 PNG 图像和 PNG mask。
    分类标签由 mask 动态计算：mask 中有像素 > 0 则为阳性（1），否则为阴性（0）。
    采用统一的数据处理流程。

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

        normalize = transforms.Normalize(
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        )
        if is_train:
            self.transform = transforms.Compose(
                [
                    transforms.RandomResizedCrop(
                        224, scale=(0.2, 1.0), interpolation=Image.BICUBIC
                    ),
                    transforms.RandomHorizontalFlip(),
                    RandomAugment(
                        2, 7, isPIL=True,
                        augs=[
                            "Identity", "AutoContrast", "Equalize",
                            "Brightness", "Sharpness", "ShearX",
                            "ShearY", "TranslateX", "TranslateY", "Rotate",
                        ],
                    ),
                    transforms.ToTensor(),
                    normalize,
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize([224, 224]),
                    transforms.ToTensor(),
                    normalize,
                ]
            )

        self.seg_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize([224, 224], interpolation=InterpolationMode.NEAREST),
        ])

    def __getitem__(self, index):
        img_path = self.img_root + self.img_path_list[index] + '.png'
        seg_path = self.seg_root + self.img_path_list[index] + '.png'
        img = PIL.Image.open(img_path).convert('RGB')
        image = self.transform(img)

        seg_map = PIL.Image.open(seg_path)
        seg_map = self.seg_transform(seg_map)
        seg_map = (seg_map > 0).type(torch.int)
        class_label = np.array([int(torch.sum(seg_map) > 0)])
        return {"image": image, "label": class_label}

    def __len__(self):
        return len(self.img_path_list)


class Chestxray14_Dataset(Dataset):
    """ChestX-ray14 多标签分类数据集。

    CSV 格式（官方划分）：
        img_path, Image Index, Finding Label, atelectasis, cardiomegaly, ...
    共 14 个疾病类别的多标签分类任务。
    img_path 为绝对路径，需要替换为实际 root。
    """

    def __init__(self, csv_path, root='', is_train=False, pct=0.01):
        data_info = pd.read_csv(csv_path)
        self.root = root

        if is_train:
            print("Fine-tune on ", 100 * pct, "%")
            total_len = int(pct * len(data_info))
            choice_list = np.random.choice(
                range(len(data_info)), size=total_len, replace=False
            )
            self.img_path_list = np.asarray(data_info.iloc[:, 0])[choice_list]
            # 标签从第 4 列开始（前 3 列是 img_path, Image Index, Finding Label）
            self.class_list = np.asarray(data_info.iloc[:, 3:])[choice_list]
        else:
            self.img_path_list = np.asarray(data_info.iloc[:, 0])
            self.class_list = np.asarray(data_info.iloc[:, 3:])

        normalize = transforms.Normalize(
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        )
        if is_train:
            self.transform = transforms.Compose(
                [
                    transforms.RandomResizedCrop(
                        224, scale=(0.2, 1.0), interpolation=Image.BICUBIC
                    ),
                    transforms.RandomHorizontalFlip(),
                    RandomAugment(
                        2, 7, isPIL=True,
                        augs=[
                            "Identity", "AutoContrast", "Equalize",
                            "Brightness", "Sharpness", "ShearX", "ShearY",
                            "TranslateX", "TranslateY", "Rotate",
                        ],
                    ),
                    transforms.ToTensor(),
                    normalize,
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize([224, 224]),
                    transforms.ToTensor(),
                    normalize,
                ]
            )

    def __getitem__(self, index):
        img_path = self.img_path_list[index]
        class_label = self.class_list[index]  # (14,) 多标签

        # CSV 中的路径已经是完整路径，直接使用
        img = PIL.Image.open(img_path).convert('RGB')
        image = self.transform(img)
        return {"image": image, "label": class_label}

    def __len__(self):
        return len(self.img_path_list)

