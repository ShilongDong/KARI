import pytorch_lightning as pl
from torch.utils.data import DataLoader

from kari_repro.data.pretrain_dataset import RadGraphPretrainDataset, radgraph_collate_fn
from kari_repro.data.transforms import DataTransforms


class KARIPretrainDataModule(pl.LightningDataModule):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.config = config

    def _make_dataset(self, split: str, is_train: bool):
        transform = DataTransforms(is_train=is_train, crop_size=self.config["crop_size"])
        # 预训练使用官方 training+test，官方 validation 仅用于早停和模型选择
        if split == "train":
            json_paths = [
                self.config["rad_graph_train_json"],
                self.config.get("rad_graph_test_json", self.config["rad_graph_val_json"]),
            ]
        else:
            json_paths = [self.config["rad_graph_val_json"]]
        return RadGraphPretrainDataset(
            rad_graph_json_paths=json_paths,
            adj_mtx_path=self.config["adj_mtx_path"],
            split=split,
            transform=transform,
            data_pct=self.config.get("data_pct", 1.0) if is_train else 1.0,
            imsize=self.config.get("image_size", 256),
        )

    def train_dataloader(self):
        dataset = self._make_dataset("train", True)
        return DataLoader(
            dataset,
            batch_size=self.config.get("batch_size", 48),
            shuffle=True,
            drop_last=True,
            pin_memory=True,
            num_workers=self.config.get("num_workers", 8),
            collate_fn=radgraph_collate_fn,
        )

    def val_dataloader(self):
        dataset = self._make_dataset("valid", False)
        return DataLoader(
            dataset,
            batch_size=self.config.get("batch_size", 48),
            shuffle=False,
            drop_last=True,
            pin_memory=True,
            num_workers=self.config.get("num_workers", 8),
            collate_fn=radgraph_collate_fn,
        )

    def test_dataloader(self):
        dataset = self._make_dataset("test", False)
        return DataLoader(
            dataset,
            batch_size=self.config.get("batch_size", 48),
            shuffle=False,
            drop_last=False,
            pin_memory=True,
            num_workers=self.config.get("num_workers", 8),
            collate_fn=radgraph_collate_fn,
        )
