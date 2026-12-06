from pathlib import Path

from PIL import Image


def get_img(img_path: str | Path, scale: int, transform=None):
    """
    加载图像并转为 RGB。
    尺寸调整由 transform (RandomResizedCrop / Resize) 处理。
    """
    img_path = Path(img_path)
    img = Image.open(img_path).convert("RGB")
    if transform is not None:
        img = transform(img)
    return img
