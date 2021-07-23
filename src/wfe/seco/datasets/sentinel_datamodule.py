from typing import Optional

import numpy as np
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from torchvision.transforms import Compose
from wfe.datamodules import transforms as wfetransforms
from wfe.datamodules.datasets.csv_dataset import SentinelTimeSeriesCSVDatasetLabels


class SentinelDataModuleWithLabels(LightningDataModule):

    def __init__(
        self,
        csv_file: str,
        chip_size: int,
        labels_base_path: str,
        token: Optional[str] = None,
        batch_size=32,
        tile_names=None,
    ):
        super().__init__()
        self.csv_file = csv_file
        self.chip_size = chip_size
        self.labels_base_path = labels_base_path
        self.token = token
        self.batch_size = batch_size
        self.tile_names = tile_names

    def setup(self, stage=None):

        transform = Compose([
            wfetransforms.ItemBands([3, 2, 1]),
            wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
            wfetransforms.SouthEnglandLabelsCropNoCrop(),
            wfetransforms.ComputeDaskToNumpy(np.int16),
            wfetransforms.ItemResize((128, 128)),
            wfetransforms.ItemTopNRevisitsNoZeros(7, channels=[0, 1, 2]),
            wfetransforms.ItemDropKey(key='timestamps'),
            wfetransforms.ItemNormalizeAndPrepareForSegmentation(),
            wfetransforms.ItemSelectTimeStep(0),
        ])

        self.train_dataset = SentinelTimeSeriesCSVDatasetLabels(
            self.csv_file,
            self.chip_size,
            self.labels_base_path,
            transform=transform,
            token=self.token,
            tile_names=self.tile_names,
        )

        self.val_dataset = self.train_dataset

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=8,
            drop_last=True,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=8,
            drop_last=True,
            pin_memory=True,
        )
