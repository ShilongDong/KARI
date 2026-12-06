# KARI

Official implementation of **KARI: Knowledge-Anchored Adaptation of Vision Foundation Models for Radiological Image Interpretation**.

KARI adapts DINOv3 to radiological images with a hierarchical clinical knowledge base and supervision at the global, entity, and region levels. The repository contains knowledge-guided pre-training, downstream classification, segmentation and detection, cross-domain classification, backbone-scaling experiments, and ablation configurations.

## Repository structure

```text
KARI/
├── configs/                    # Pre-training, ablation, and scaling configurations
├── data/                       # Dataset split files (images are not distributed)
├── Finetuning/
│   ├── classification/         # Chest X-ray classification
│   ├── segmentation/           # SIIM-ACR and COVID-19 Rural segmentation
│   ├── detection/              # RSNA Pneumonia detection
│   └── cross_domain/           # BUSI, Puberty, and Chest CT classification
├── kari_repro/                 # KARI model, losses, data module, and scheduler
├── preprocess/                 # Dataset split generation utilities
├── train_kari.py               # Knowledge-guided pre-training entry point
├── run_train.sh                # Main pre-training command
├── run_train_dino.sh           # ViT-S/ViT-L scaling commands
└── run_adapt_ablation.sh       # Backbone adaptation ablations
```

## Environment

The experiments were developed with Python 3.10 and PyTorch on NVIDIA GPUs. We recommend creating an isolated Conda environment:

```bash
conda create -n DLpytorch python=3.10 -y
conda activate DLpytorch
pip install -r requirements.txt
pip install -e .
```

The bundled DINOv3 source is imported directly by KARI. Its license and model documentation are retained under `dinov3-main/`.

NVIDIA Apex is optional and is only needed for fused optimizers. The reported experiments use AdamW and do not require Apex.

## External model assets

The following assets are not redistributed in this repository and must be obtained from their original providers:

1. DINOv3 ViT-B/16 weights:

```text
dinov3-main/weight/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
```

2. BioClinicalBERT files:

```text
weight/Bio_ClinicalBERT/
```

3. For the scaling experiments, place the corresponding ViT-S/16 and ViT-L/16 weights under `dinov3-main/weight/` and update the scaling configurations when necessary.

All paths in the JSON and YAML configuration files are examples from the training environment. Update `data_root`, split-file paths, model paths, and `output_dir` before running the code.

## Knowledge base and MIMIC-CXR preparation

KARI uses MIMIC-CXR images matched with RadGraph structured annotations. The default configuration expects:

```text
Index/
├── rad_graph_metric_train.json
├── rad_graph_metric_validate.json
├── rad_graph_metric_test.json
└── landmark_observation_adj_mtx.npy
```

## Knowledge-guided pre-training

The main configuration is `configs/pretrain_kari.json`. It uses DINOv3 ViT-B/16, two GPUs, a per-GPU batch size of 128, and a total batch size of 256.

The official MIMIC-CXR training and test indices are used for parameter optimization. The official validation split is excluded from gradient updates and is used for early stopping and checkpoint selection.

Run pre-training with:

```bash
python train_kari.py \
  --config configs/pretrain_kari.json \
  --devices 2
```

or:

```bash
bash run_train.sh
```

The output directory contains `resolved_config.json`, training logs, the last checkpoint, and checkpoints ranked by validation loss. Checkpoints follow the pattern:

```text
kari-epoch=XXX-val_loss=X.XXXX.ckpt
```

## Downstream classification

Chest X-ray classification configurations are provided for RSNA Pneumonia, SIIM-ACR, COVID-19 CXR-2, and ChestX-ray14.

```bash
cd Finetuning/classification
python train_ft.py \
  --config configs/rsna.yaml \
  --gpu 0 \
  --data_pct 0.01 \
  --batch_size 48
```

For the 1%, 10%, and 100% labeled-data settings, use `data_pct` values of `0.01`, `0.1`, and `1.0`, with batch sizes of 48, 64, and 128, respectively. The validation and test splits remain unchanged.

## Segmentation

```bash
cd Finetuning/segmentation
python train_seg.py --config configs/siim_seg.yaml --gpu 0
```

Available configurations:

- `configs/siim_seg.yaml`
- `configs/covid_seg.yaml`

The best checkpoint is selected using validation Dice.

## Detection

```bash
cd Finetuning/detection
python train_det.py --config configs/rsna_det.yaml --gpu 0
```

The RSNA detector uses a three-scale YOLOv3 head, and the best checkpoint is selected using validation mAP.

## Cross-domain classification

Cross-domain configurations are provided for BUSI ultrasound, the private Puberty hand X-ray dataset, and Chest CT:

```bash
cd Finetuning/cross_domain
python train_cd.py --config configs/busi.yaml --gpu 0
python train_cd.py --config configs/puberty.yaml --gpu 0
python train_cd.py --config configs/chest_ct.yaml --gpu 0
```

BUSI and Puberty split-generation utilities are provided under `preprocess/`. Chest CT should retain its supplied training, validation, and test partitions and should be converted to the CSV format expected by `Finetuning/cross_domain/dataset/dataset.py`.

The private Puberty images are not distributed. Any private split files released with the code must use de-identified, non-reversible research identifiers and must not expose hospital patient or visit numbers.

## Ablations and backbone scaling

Ablation configurations are located under `configs/`:

- `ablation_wo_multiscale.json`
- `ablation_wo_proto.json`
- `ablation_wo_cl.json`
- `adapt_full_ft.json`
- `adapt_frozen_vit.json`

Run the corresponding shell scripts after updating the paths and GPU indices:

```bash
bash run_adapt_ablation.sh
bash run_train_dino.sh
```

## Reproducibility notes

- The main pre-training seed is 42.
- Low-label downstream subsets use NumPy seed 98 and are sampled once without replacement.
- Validation data are used only for model selection and early stopping.
- Configuration files saved in each output directory record the effective run settings.

## Code and models

The public release will provide the finalized code and trained model checkpoints in accordance with the paper's release statement.
