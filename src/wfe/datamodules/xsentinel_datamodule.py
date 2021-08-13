import os
from typing import Any
from typing import List
from typing import Optional
from typing import Tuple

from loguru import logger
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from wfe.datamodules.datasets.xsentinel_datasets import CSVDatasetBuilder
from wfe.datamodules.datasets.xsentinel_datasets import SentinelTimeSeriesCSVDataset

import pandas as pd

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
        transforms: Any = None,
        batch_size: int = 32,
        num_workers: int = 16,
        token: Optional[str] = None,
        max_train_size: Optional[int] = None,
        max_val_size: Optional[int] = None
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
            split (Tuple[int, int, int], optional): Split percentages fro train, val, test
            transforms (Any): transforms to apply to dataset
            batch_size (int, optional): batch size. Defaults to 32.
            num_workers (int, optional): num workers for dataset
            token (Optional[str], optional): GCP auth .json token file. Defaults to None.
            max_train_size (Optional[int], optional): Max size of train data (will be sampled)
            max_val_size (Optional[int], optional): Max size of val data (will be sampled)
        """
        super().__init__()
        self.zarr_root_dirs = zarr_root_dirs
        self.zarr_labels_root_dirs = zarr_labels_root_dirs
        self.zarr_patch_size = zarr_patch_size
        self.chip_size = chip_size
        self.rechunk = rechunk
        self.token = token
        self.transforms = transforms
        self.batch_size = batch_size
        self.split = split
        self.csv_file = csv_file
        self.overwrite_csv = overwrite_csv
        self.num_workers = num_workers
        self.max_train_size = max_train_size
        self.max_val_size = max_val_size

    def prepare_data(self):
        # this is called only in one GPU
        if self.rechunk:
            logger.info('Rechunking dataset...')
            raise NotImplementedError
        print ("------- prepare data ---------",os.path.exists(self.csv_file),  self.overwrite_csv )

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
            print ("----- created csv ------")
            self._df = csv_builder.save_csv(self.csv_file)
        else:
            print ("----- loaded csv ------")
            self._df = pd.read_csv(self.csv_file)

        print ("------ cvs shape ", self._df.shape, self._df.columns)

    def setup(self, stage=None):
        # this is called for each GPU
        self.train_dataset = SentinelTimeSeriesCSVDataset(
            self.csv_file,
            self.chip_size,
            split='train',
            transform=self.transforms,
            token=self.token,
            max_size = self.max_train_size
        )

        self.val_dataset = SentinelTimeSeriesCSVDataset(
            self.csv_file,
            self.chip_size,
            split='val',
            transform=self.transforms,
            token=self.token,
            max_size = self.max_val_size
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=True,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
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
        transforms: Any = None,
        batch_size: int = 32,
        num_workers: int = 16,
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
            split (Tuple[int, int, int], optional): Split percentages fro train, val, test
            transforms (Any): transforms to apply to dataset
            batch_size (int, optional): batch size. Defaults to 32.
            num_workers (int, optional): num workers for dataset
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
        self.transforms = transforms
        self.csv_file = csv_file
        self.overwrite_csv = overwrite_csv
        self.num_workers = num_workers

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
            self._df = csv_builder.save_csv(self.csv_file)

    def setup(self, stage=None):
        # this is called for each GPU
        self.train_dataset = SentinelTimeSeriesCSVDataset(
            self.csv_file,
            self.chip_size,
            split='train',
            transform=self.transforms,
            token=self.token,
        )

        self.val_dataset = SentinelTimeSeriesCSVDataset(
            self.csv_file,
            self.chip_size,
            split='val',
            transform=self.transforms,
            token=self.token,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=True,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=True,
            pin_memory=True,
        )
