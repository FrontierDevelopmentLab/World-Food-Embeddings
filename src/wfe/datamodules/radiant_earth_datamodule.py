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
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from wfe.data.utils import mParallel
from wfe.datamodules.datasets.radiant_earth_dataset import RadiantEarthSourceDataset
from wfe.datamodules.datasets.utils import convert_timestamps_to_dates

class RadientEarthDataModule(LightningDataModule):
    def __init__(
        self,
        transforms: Any = None,
        batch_size: int = 32,
        num_workers: int = 16,
        cache_path: Optional[str] = None,
        generate_cache: bool = False,
        cache_preprocess: Optional[Any] = None,
        cache_jobs: Optional[int] = 10,
        radiant_earth_source_dataset: Optional[Any] = None,
        split: Tuple[int, int, int] = (80, 20, 0),
        seed: int = 72
    ):
        """
        Radient Earth South Africa challenge data module.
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
        self.cache_jobs = cache_jobs
        self.radiant_earth_source_dataset = radiant_earth_source_dataset 
        self.chip_files = None  # to be populated in prepare
        self.split = split
        self.seed = seed
        if not self.generate_cache:
            self.chip_files = glob(f'{self.cache_path}/**/chip.pkl', recursive=True)


    def prepare_data(self):
        """This method is run only once. If generate_cache is set
        to True, it will create a cache on local disk, otherwise it will do
        nothing.
        """
        if self.generate_cache:
            logger.info(
                f'Getting files to create cache for chips',
            )

            redset = self.radiant_earth_source_dataset