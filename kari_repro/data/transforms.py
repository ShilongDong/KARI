from PIL import Image
from torchvision import transforms

# ImageNet 归一化参数 (DeiT 预训练时使用)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DataTransforms:
    """预训练数据增强流程。"""

    def __init__(self, is_train: bool = True, crop_size: int = 224) -> None:
        if is_train:
            self.transforms = transforms.Compose([
                transforms.RandomResizedCrop(crop_size, scale=(0.2, 1.0), interpolation=Image.BICUBIC),
                # 注意: 不使用 RandomHorizontalFlip，因为 CXR 有左右解剖区分，
                # 且 CL 损失依赖 left_/right_ 解剖位置标签
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            self.transforms = transforms.Compose([
                transforms.Resize([crop_size, crop_size]),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

    def __call__(self, image):
        return self.transforms(image)


