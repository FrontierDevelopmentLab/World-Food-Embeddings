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
        normalization: str,
        train_tile_names: str,
        val_tile_names: str,
        token: Optional[str] = None,
        batch_size=32,
        chip_resize_to=128,
        send_to_cuda=True,
        num_workers=0
    ):
        assert normalization in ['imagenet', '0to255']

        super().__init__()
        self.csv_file = csv_file
        self.chip_size = chip_size
        self.labels_base_path = labels_base_path
        self.token = token
        self.batch_size = batch_size
        self.train_tile_names = train_tile_names
        self.val_tile_names = val_tile_names
        self.normalization = normalization
        self.chip_resize_to = chip_resize_to
        self.send_to_cuda = send_to_cuda
        self.num_workers = num_workers

    def setup(self, stage=None):

        if self.normalization == 'imagenet':
            normalization_transform = wfetransforms.ItemImageNetNormalizeAndPrepareForSegmentation()
        else:
            normalization_transform = wfetransforms.Item0to255NormalizeAndPrepareForSegmentation()

        extra_transforms = []
        if self.send_to_cuda:
            extra_transforms = [wfetransforms.ItemToCuda()]

        transform = Compose([
            wfetransforms.ItemBands([3, 2, 1]),
            wfetransforms.SouthEnglandLabelsDigimapCropNoCrop(),
            #wfetransforms.ItemResize((self.chip_resize_to, self.chip_resize_to)),

            wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
            wfetransforms.ItemTopNRevisitsNoZeros(3, channels=[0, 1, 2]),

            wfetransforms.ItemDropKey(key='timestamps'),
            wfetransforms.ComputeDaskToNumpy(np.int16),
            normalization_transform,
            wfetransforms.ItemSelectTimeStep(0),
        ] + extra_transforms)

        self.train_dataset = SentinelTimeSeriesCSVDatasetLabels(
            self.csv_file,
            self.chip_size,
            self.labels_base_path,
            transform=transform,
            token=self.token,
            tile_names=self.train_tile_names,
        )

        self.val_dataset = SentinelTimeSeriesCSVDatasetLabels(
            self.csv_file,
            self.chip_size,
            self.labels_base_path,
            transform=transform,
            token=self.token,
            tile_names=self.val_tile_names,
        )



    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=True,
            pin_memory=False,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=True,
            pin_memory=False,
        )
