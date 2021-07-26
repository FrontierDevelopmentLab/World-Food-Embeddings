import os
from typing import List
from typing import Optional
from typing import Tuple

import numpy as np
import torch
from loguru import logger
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from torchvision.transforms import Compose
from wfe.datamodules import transforms as wfetransforms
from wfe.datamodules.datasets.sentinel_datasets import CSVDatasetBuilder
from wfe.datamodules.datasets.sentinel_datasets import SentinelTimeSeriesCSVDataset


class SentinelSupervisedDataModule(LightningDataModule):
    def __init__(
        self,
        zarr_root_dirs: List[str],
        zarr_labels_root_dirs: List[str] = None,
        csv_file: str = None,
        zarr_patch_size: int = 1000,
        chip_size: int = 224,
        overwrite_csv: bool = True,
        rechunk: bool = False,
        split: Tuple[int, int, int] = (70, 20, 10),
        batch_size: int = 32,
        token: Optional[str] = None,
    ):
        """Init the SentinelSupervisedDataModule

        Args:
            zarr_root_dirs (List[str]): the zarr datasets root dirs
            zarr_labels_root_dirs (List[str]): the zarr datasets labels root dirs
            csv_file (str): csv file where to store/load the chip dataset
            zarr_patch_size (int): the patch size in the zarr source
            chip_size (int): the chip size to extract from zarr patches
            labels_base_path (str): labels patch_size
            overwrite_csv (bool, optional): If csv should be overwritten. Defaults to True.
            rechunk (bool, optional): Rechunk dataset to chip sizes. Defaults to False.
            batch_size (int, optional): batch size. Defaults to 32.
            tile_names (dict, optional): Which tiles to use for each dataset (train,val,test)
                                        Example: {"train": ["12TVB", "39UV"],
                                                  "val": ["10OB", "19UV"]}. Defaults to None.
            token (Optional[str], optional): GCP auth .json token file. Defaults to None.
        """
        super().__init__()
        self.zarr_root_dirs = zarr_root_dirs
        self.zarr_labels_root_dirs = zarr_labels_root_dirs
        self.zarr_patch_size = zarr_patch_size
        self.chip_size = chip_size
        self.rechunk = rechunk
        self.token = token
        self.batch_size = batch_size
        self.split = split
        self.csv_file = csv_file
        self.overwrite_csv = overwrite_csv

    def prepare_data(self):
        # this is called only in one GPU
        if self.rechunk:
            logger.info('Rechunking dataset...')
            raise NotImplementedError

        if not os.path.exists(self.csv_file) or self.overwrite_csv:
            logger.info('Creating CSV chip slices...')
            csv_builder = CSVDatasetBuilder(
                self.zarr_root_dirs,
                self.zarr_labels_root_dirs,
                self.zarr_patch_size,
                self.chip_size,
                self.split,
                token=self.token,
            )
            csv_builder.save_csv(self.csv_file)

    def setup(self, stage=None):
        # this is called for each GPU
        transform = Compose(
            [
                wfetransforms.ItemBands([3, 2, 1]),
                wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
                wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
                wfetransforms.ItemTopNRevisitsNoZeros(1),
                wfetransforms.ComputeDaskToNumpy(['label', 'chip', 'mask'], np.int16),
                wfetransforms.SouthEnglandLabelsCropNoCrop(),
                wfetransforms.ItemToTensor(['chip', 'label'], torch.float32),
            ],
        )

        self.train_dataset = SentinelTimeSeriesCSVDataset(
            self.csv_file,
            self.chip_size,
            split='train',
            transform=transform,
            token=self.token,
        )

        self.val_dataset = SentinelTimeSeriesCSVDataset(
            self.csv_file,
            self.chip_size,
            split='val',
            transform=transform,
            token=self.token,
        )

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
            shuffle=False,
            num_workers=8,
            drop_last=True,
            pin_memory=True,
        )


class SentinelDataModule(LightningDataModule):
    def __init__(
        self,
        zarr_root_dirs: List[str],
        csv_file: str = None,
        zarr_patch_size: int = 1000,
        chip_size: int = 224,
        overwrite_csv: bool = True,
        rechunk: bool = False,
        split: Tuple[int, int, int] = (70, 20, 10),
        batch_size: int = 32,
        token: Optional[str] = None,
    ):
        """Init the SentinelSupervisedDataModule

        Args:
            zarr_root_dirs (List[str]): the zarr datasets root dirs
            csv_file (str): csv file where to store/load the chip dataset
            zarr_patch_size (int): the patch size in the zarr source
            chip_size (int): the chip size to extract from zarr patches
            labels_base_path (str): labels patch_size
            overwrite_csv (bool, optional): If csv should be overwritten. Defaults to True.
            rechunk (bool, optional): Rechunk dataset to chip sizes. Defaults to False.
            batch_size (int, optional): batch size. Defaults to 32.
            tile_names (dict, optional): Which tiles to use for each dataset (train,val,test)
                                        Example: {"train": ["12TVB", "39UV"],
                                                  "val": ["10OB", "19UV"]}. Defaults to None.
            token (Optional[str], optional): GCP auth .json token file. Defaults to None.
        """
        super().__init__()
        self.zarr_root_dirs = zarr_root_dirs
        self.zarr_patch_size = zarr_patch_size
        self.chip_size = chip_size
        self.rechunk = rechunk
        self.token = token
        self.batch_size = batch_size
        self.split = split
        self.csv_file = csv_file
        self.overwrite_csv = overwrite_csv

    def prepare_data(self):
        # this is called only in one GPU
        if self.rechunk:
            logger.info('Rechunking dataset...')
            raise NotImplementedError

        if not os.path.exists(self.csv_file) or self.overwrite_csv:
            logger.info('Creating CSV chip slices...')
            csv_builder = CSVDatasetBuilder(
                zarr_root_dirs=self.zarr_root_dirs,
                zarr_patch_size=self.zarr_patch_size,
                chip_size=self.chip_size,
                split=self.split,
                token=self.token,
            )
            csv_builder.save_csv(self.csv_file)

    def setup(self, stage=None):
        # this is called for each GPU
        transform = Compose(
            [
                wfetransforms.ItemBands([3, 2, 1]),
                wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
                wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
                wfetransforms.ItemTopNRevisitsNoZeros(1),
                wfetransforms.ComputeDaskToNumpy(['chip', 'mask'], np.int16),
                wfetransforms.ItemToTensor(['chip'], torch.float32),
            ],
        )

        self.train_dataset = SentinelTimeSeriesCSVDataset(
            self.csv_file,
            self.chip_size,
            split='train',
            transform=transform,
            token=self.token,
        )

        self.val_dataset = SentinelTimeSeriesCSVDataset(
            self.csv_file,
            self.chip_size,
            split='val',
            transform=transform,
            token=self.token,
        )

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
            shuffle=False,
            num_workers=8,
            drop_last=True,
            pin_memory=True,
        )
