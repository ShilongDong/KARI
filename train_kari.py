import argparse
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger

# 启用 TF32 加速 fp32 矩阵乘法 (Tensor Core 优化, 对训练精度无影响)
torch.set_float32_matmul_precision("high")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kari_repro.data.datamodule import KARIPretrainDataModule
from kari_repro.models.kari import KARIModule
from kari_repro.utils.config import load_config, save_config, update_config_from_args


def build_parser():
    parser = argparse.ArgumentParser(description="KARI 预训练: 疾病查询解码器")
    parser.add_argument("--config", type=str, default="configs/pretrain_kari.json")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--data_pct", type=float, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--devices", default=None)
    parser.add_argument("--accelerator", default=None)
    parser.add_argument("--strategy", default=None)
    parser.add_argument("--precision", default=None)
    parser.add_argument("--accumulate_grad_batches", type=int, default=None)
    parser.add_argument("--logger", choices=["csv", "tensorboard", "none"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fast_dev_run", action="store_true")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    config = update_config_from_args(config, args)

    pl.seed_everything(config.get("seed", 42), workers=True)

    output_dir = Path(config.get("output_dir", "outputs/kari_pretrain"))
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "resolved_config.json")

    datamodule = KARIPretrainDataModule(config)
    model = KARIModule(config)

    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            monitor="val_loss",
            dirpath=str(output_dir / "checkpoints"),
            filename="kari-{epoch:03d}-{val_loss:.4f}",
            save_last=True,
            save_top_k=config.get("save_top_k", 5),
            mode="min",
        ),
    ]
    if config.get("early_stop_patience", 0) and config.get("early_stop_patience", 0) > 0:
        callbacks.append(
            EarlyStopping(
                monitor="val_loss",
                min_delta=0.0,
                patience=config.get("early_stop_patience", 5),
                mode="min",
            )
        )

    logger_name = config.get("logger", "csv")
    if logger_name == "tensorboard":
        logger = [
            TensorBoardLogger(save_dir=str(output_dir), name="tb_logs"),
            CSVLogger(save_dir=str(output_dir), name="csv_logs"),
        ]
    elif logger_name == "none":
        logger = False
    else:
        logger = CSVLogger(save_dir=str(output_dir), name="csv_logs")

    strategy = config.get("strategy", "auto")
    if strategy == "ddp":
        from pytorch_lightning.strategies import DDPStrategy
        # 消融 (w/o Proto / w/o CL) 关闭某分支会导致部分参数无梯度,
        # 此时需 find_unused_parameters=True; 完整方法保持 False (更快)。
        strategy = DDPStrategy(
            find_unused_parameters=config.get("find_unused_parameters", False)
        )

    trainer = pl.Trainer(
        accelerator=config.get("accelerator", "auto"),
        devices=config.get("devices", "auto"),
        strategy=strategy,
        precision=config.get("precision", "32-true"),
        max_epochs=config.get("max_epochs", 50),
        accumulate_grad_batches=config.get("accumulate_grad_batches", 1),
        gradient_clip_val=config.get("gradient_clip_val", None),
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=config.get("log_every_n_steps", 20),
        deterministic=True,
        fast_dev_run=args.fast_dev_run,
    )
    trainer.fit(model, datamodule=datamodule,
               ckpt_path=str(output_dir / "checkpoints" / "last.ckpt")
               if (output_dir / "checkpoints" / "last.ckpt").exists() else None)


if __name__ == "__main__":
    main()
