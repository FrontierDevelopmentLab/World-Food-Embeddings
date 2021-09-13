import os
from glob import glob
from itertools import product
from typing import Any
from typing import Optional
from typing import Tuple

import numpy as np
import torch
import pickle
from joblib import delayed
from loguru import logger
import pickle
from progressbar import progressbar as pbar
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from wfe.data.utils import mParallel
from wfe.datamodules.datasets.radiant_earth_dataset import RadiantEarthSourceDataset, RadiantEarthCachedDataset
from wfe.datamodules.datasets.utils import convert_timestamps_to_dates

class RadiantEarthDataModule(LightningDataModule):
    def __init__(
        self,
        transforms: Any = None,
        batch_size: int = 8,
        num_workers: int = 16,
        cache_path: Optional[str] = None,
        generate_cache: bool = False,
        cache_preprocess: Optional[Any] = None,
        cache_jobs: Optional[int] = 10,
        transform: Optional[Any] = None,
        radiant_earth_source_dataset: Optional[Any] = None,
        split: Tuple[int, int, int] = (80, 20, 0),
        seed: int = 72
    ):
        """
        Radiant Earth South Africa challenge data module.
        It creates a cache from bucket using prepare_data() method.

        Args:
            transforms (Any, optional): Transforms to apply after loading from cache. Defaults to None.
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
        self.transforms = transforms
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cache_path = cache_path
        self.generate_cache = generate_cache
        self.cache_preprocess = cache_preprocess
        self.transform = transform
        self.cache_jobs = cache_jobs
        self.radiant_earth_source_dataset = radiant_earth_source_dataset 
        self.chip_files = None  # to be populated in prepare
        self.split = split
        self.seed = seed
        if not self.generate_cache:
            self.chip_files = glob(f'{self.cache_path}/**/*.pkl', recursive=True)

    def prepare_data(self):
        """This method is run only once. If generate_cache is set
        to True, it will create a cache on local disk, otherwise it will do
        nothing.
        """
        if self.generate_cache:
            logger.info(
                f'Getting files to create cache for chips on {self.cache_path}',
            )

            redset = self.radiant_earth_source_dataset
            os.makedirs(self.cache_path, exist_ok=True)


            for c in pbar(redset.chips[:1650]):
                c = c.as_dict()
                if "chip_id" in c.keys():
                    save_chip(c, self.cache_preprocess, self.cache_path)
                else:
                    print ("skipping")
            """
            chips = [i for i in redset.chips]
            res = mParallel(n_jobs=self.cache_jobs, verbose=30)(
                delayed(save_chip)(c.as_dict(), self.cache_preprocess, self.cache_path) for c in chips
            )
            """
            self.chip_files = glob(f'{self.cache_path}/**/*.pkl', recursive=True)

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

        self.train_dataset = RadiantEarthCachedDataset(self.train_chip_files, transform=self.transform)
        self.val_dataset   = RadiantEarthCachedDataset(self.val_chip_files, transform=self.transform)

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

def save_chip(chip_dict, cache_preprocess, cache_path):
    
    if cache_preprocess is not None:
        chip_dict = cache_preprocess(chip_dict)

    with open(f"{cache_path}/{chip_dict['chip_id']}.pkl", "wb") as f:
        pickle.dump(chip_dict, f)
