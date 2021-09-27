import os
import pickle
from glob import glob
from itertools import product
from typing import Any
from typing import Optional
from typing import Tuple

import numpy as np
import torch
from joblib import delayed
from loguru import logger
from progressbar import progressbar as pbar
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from wfe.datamodules.datasets.radiant_earth_dataset import RadiantEarthCachedDataset


class RadiantEarthDataModule(LightningDataModule):
    def __init__(
        self,
        batch_size: int = 8,
        num_workers: int = 16,
        cache_path: Optional[str] = None,
        train_transform: Optional[Any] = None,
        val_transform: Optional[Any] = None,
        split: Tuple[int, int, int] = (80, 20, 0),
        seed: int = 72,
    ):
        """
        Radiant Earth South Africa challenge data module.
        It creates a cache from bucket using prepare_data() method.

        Args:
            batch_size (int, optional): dm batch size. Defaults to 32.
            num_workers (int, optional): Num of workers for the dm. Defaults to 16.
            cache_path (Optional[str], optional): cache path. Defaults to None.
            generate_cache (bool, optional): Set to true if you want to generarte new cache. Defaults to False.
            cache_preprocess (Optional[Any], optional): The preprocess transforms to apply before caching. Defaults to None.
            cache_jobs (Optional[int], optional): Number of joblib jobs to use at cache creation time. Defaults to 10.
            radiant_earth_source_dataset (Optional[int]): A RadiantEarthSourceDataset object, only needed to create cache
            split (Tuple[int,int,int]): The dataset split in train,val,test.
            seed (int): seed for random split
        """
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cache_path = cache_path
        self.train_transform = train_transform
        self.val_transform = val_transform
        self.split = split
        self.seed = seed
        self.chip_files = glob(f'{self.cache_path}/**/*.pbz2', recursive=True)

    def setup(self, stage=None):
        ntest = int(self.split[2] / 100 * len(self.chip_files))
        nval = int(self.split[1] / 100 * len(self.chip_files))
        ntrain = len(self.chip_files) - ntest - nval
        self.train_chip_files, self.val_chip_files, _ = torch.utils.data.random_split(
            self.chip_files,
            [
                ntrain, nval, ntest,
            ],
            generator=torch.Generator().manual_seed(self.seed),
        )

        self.train_dataset = RadiantEarthCachedDataset(self.train_chip_files, transform=self.train_transform)
        self.val_dataset = RadiantEarthCachedDataset(self.val_chip_files, transform=self.val_transform)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            # prefetch_factor=2,
            persistent_workers=False,
            drop_last=True,
            shuffle=True,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            # prefetch_factor=1,
            persistent_workers=False,
            drop_last=True,
            shuffle=False,
            pin_memory=True,
        )
