"""
可视化 RSNA 和 SIIM 分割数据集样本。
用法: python visualize_samples.py
生成: vis_rsna.png, vis_siim.png
"""
import sys
import os
import numpy as np
import pandas as pd
import PIL
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pydicom
from skimage import exposure


def read_dcm(dcm_path):
    dcm_data = pydicom.dcmread(dcm_path)
    img = dcm_data.pixel_array.astype(float) / 255.
    img = exposure.equalize_hist(img)
    img = (255 * img).astype(np.uint8)
    img = PIL.Image.fromarray(img).convert('RGB')
    return np.array(img)


def vis_rsna(csv_path, root, out_path='vis_rsna.png', n_samples=4):
    """可视化 RSNA 样本：原图 + bbox mask 叠加"""
    data_info = pd.read_csv(csv_path)
    cls_col = "classes_x" if "classes_x" in data_info.columns else "classes"
    bbox_col = "boxes_x" if "boxes_x" in data_info.columns else "boxes"

    # 选阳性样本
    pos_idx = data_info[data_info[cls_col] == 1].index.tolist()
    neg_idx = data_info[data_info[cls_col] == 0].index.tolist()
    np.random.seed(42)
    chosen = np.random.choice(pos_idx, min(n_samples, len(pos_idx)), replace=False).tolist()
    # 加一个阴性样本对比
    if len(neg_idx) > 0:
        chosen.append(np.random.choice(neg_idx))

    fig, axes = plt.subplots(len(chosen), 3, figsize=(12, 4 * len(chosen)))
    if len(chosen) == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle('RSNA Segmentation Samples', fontsize=16, y=1.0)

    for row, idx in enumerate(chosen):
        img_path = root + data_info.iloc[idx]["img_path"]
        label = int(data_info.iloc[idx][cls_col])
        bbox = data_info.iloc[idx][bbox_col]

        img = read_dcm(img_path)

        # 生成 mask
        seg_map = np.zeros((1024, 1024))
        if label == 1:
            boxes = str(bbox).split('|')
            for box in boxes:
                cc = box.split(';')
                x, y, w, h = float(cc[0]), float(cc[1]), float(cc[2]), float(cc[3])
                seg_map[int(y):int(y) + int(h), int(x):int(x) + int(w)] = 1

        # 原图
        axes[row, 0].imshow(img)
        axes[row, 0].set_title(f'Image (label={label})', fontsize=10)
        axes[row, 0].axis('off')

        # mask
        axes[row, 1].imshow(seg_map, cmap='gray')
        axes[row, 1].set_title('Mask (from bbox)', fontsize=10)
        axes[row, 1].axis('off')

        # 叠加
        axes[row, 2].imshow(img)
        axes[row, 2].imshow(seg_map, alpha=0.4, cmap='Reds')
        axes[row, 2].set_title('Overlay', fontsize=10)
        axes[row, 2].axis('off')

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    print(f"Saved: {out_path}")
    plt.close()


def vis_siim(csv_path, root, out_path='vis_siim.png', n_samples=4):
    """可视化 SIIM 样本：原图 + PNG mask 叠加"""
    data_info = pd.read_csv(csv_path)
    img_ids = np.asarray(data_info.iloc[:, 0])
    encoded = data_info.iloc[:, 1].astype(str).str.strip()

    # 选阳性和阴性
    pos_idx = [i for i, ep in enumerate(encoded) if ep != '-1']
    neg_idx = [i for i, ep in enumerate(encoded) if ep == '-1']
    np.random.seed(42)
    chosen = np.random.choice(pos_idx, min(n_samples, len(pos_idx)), replace=False).tolist()
    if len(neg_idx) > 0:
        chosen.append(np.random.choice(neg_idx))

    img_root = f'{root}/png_images/'
    seg_root = f'{root}/png_masks/'

    fig, axes = plt.subplots(len(chosen), 3, figsize=(12, 4 * len(chosen)))
    if len(chosen) == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle('SIIM-ACR Segmentation Samples', fontsize=16, y=1.0)

    for row, idx in enumerate(chosen):
        iid = img_ids[idx]
        img = np.array(PIL.Image.open(img_root + iid + '.png').convert('RGB'))
        seg_map = np.array(PIL.Image.open(seg_root + iid + '.png'))
        has_mask = int(seg_map.max() > 0)

        axes[row, 0].imshow(img)
        axes[row, 0].set_title(f'Image (pos={has_mask})', fontsize=10)
        axes[row, 0].axis('off')

        axes[row, 1].imshow(seg_map, cmap='gray')
        axes[row, 1].set_title('Mask (PNG)', fontsize=10)
        axes[row, 1].axis('off')

        axes[row, 2].imshow(img)
        axes[row, 2].imshow(seg_map, alpha=0.4, cmap='Reds')
        axes[row, 2].set_title('Overlay', fontsize=10)
        axes[row, 2].axis('off')

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    print(f"Saved: {out_path}")
    plt.close()


if __name__ == '__main__':
    # 本地 Windows 路径
    rsna_csv = r'E:\MedCLIP_MGCA\KARI\data\rsna\train.csv'
    rsna_root = r'E:\MedCLIP_MGCA\data\RSNA/'
    siim_csv = r'E:\MedCLIP_MGCA\KARI\data\siimacr\train.csv'
    siim_root = r'E:\MedCLIP_MGCA\data\SIIM-ACR-pneumothorax'

    # 服务器路径（部署时切换）
    # rsna_csv = '/mnt/data/MedCLIP_MGCA/KARI/data/rsna/train.csv'
    # rsna_root = '/mnt/data/download/RSNA/'
    # siim_csv = '/mnt/data/MedCLIP_MGCA/KARI/data/siimacr/train.csv'
    # siim_root = '/mnt/data/download/SIIM-ACR-pneumothorax'

    print("=== Visualizing RSNA ===")
    vis_rsna(rsna_csv, rsna_root, 'vis_rsna.png', n_samples=4)

    print("=== Visualizing SIIM ===")
    vis_siim(siim_csv, siim_root, 'vis_siim.png', n_samples=4)

    print("Done! Check vis_rsna.png and vis_siim.png")
