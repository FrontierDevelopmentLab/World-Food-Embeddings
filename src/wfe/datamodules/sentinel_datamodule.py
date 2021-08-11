import os
from glob import glob
from itertools import product
from typing import Any
from typing import Optional

import dask.array as da
import numpy as np
import torch
import zarr
from joblib import delayed
from loguru import logger
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from wfe.data.utils import mParallel
from wfe.datamodules.datasets.sentinel_datasets import SentinelTimeSeriesCacheDataset
from wfe.datamodules.datasets.utils import convert_timestamps_to_dates


class SentinelDataModule(LightningDataModule):
    def __init__(
        self,
        transforms: Any = None,
        batch_size: int = 32,
        num_workers: int = 16,
        cache_path: Optional[str] = None,
        generate_cache: bool = False,
        cache_chip_size: Optional[int] = None,
        cache_preprocess: Optional[Any] = None,
        cache_zero_filter: Optional[float] = 0.95,
        cache_jobs: Optional[int] = 10,
        zarr_root: Optional[str] = None,
        zarr_labels_root: Optional[str] = None,
    ):
        """Init the SentinelDataModule

        Args:
            transforms (Any): transforms to apply to dataset
            batch_size (int, optional): batch size. Defaults to 32.
            num_workers (int, optional): num workers for dataset
            cache_path (Optional[str], optional): Path in local disk to store preprocessed cache data.
        """
        super().__init__()
        self.transforms = transforms
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cache_path = cache_path
        self.zarr_root = zarr_root
        self.zarr_labels_root = zarr_labels_root
        self.generate_cache = generate_cache
        self.cache_preprocess = cache_preprocess
        self.cache_zero_filter = cache_zero_filter
        self.cache_chip_size = cache_chip_size
        self.cache_jobs = cache_jobs
        self.chip_files = None  # to be populated in prepare
        if not self.generate_cache:
            self.chip_files = glob(f'{self.cache_path}/**/chip.npz', recursive=True)

    def normalize_path(self, path):
        return '/'.join(path.split('//')[1].split('/')[1:])

    def store_slices(self, path):
        try:
            patch_path = f'{self.cache_path}/{self.normalize_path(path)}'
            sample = self.cache_preprocess(self.create_item_from_zarr(path))
            array = sample['lr']
            if np.all(
                np.count_nonzero(array, axis=(2, 3))
                / (array.shape[-1] * array.shape[-1])
                > self.cache_zero_filter,
            ):
                self.save_slices(1000, self.cache_chip_size, sample, patch_path)
                return 1
            else:
                return 0
        except Exception as e:
            logger.error(f'Error while getting slices from {path} with error {e}')
            return -1

    def create_item_from_zarr(self, path):
        chip = da.from_zarr(f'{path}/data')
        item = {}
        item['chip'] = chip

        label_path = f"{self.zarr_labels_root}/{path.split('/')[-1]}"

        label = da.from_zarr(label_path)
        item['label'] = label[np.newaxis]

        mask_path = f'{path}/mask'
        perc_path = f'{path}/percentiles_0to100_5incr'
        timestamps_path = '/'.join(path.split('/')[:-1]) + '/timestamps'
        item['mask'] = da.from_zarr(mask_path)
        item['perc'] = da.from_zarr(perc_path)
        item['timestamps'] = convert_timestamps_to_dates(
            da.from_zarr(timestamps_path).compute(),
        )

        return item

    def save_slices(self, cached_chip_size, chip_size, item, patch_path):
        grid_size = cached_chip_size // chip_size
        indexes = list(product(range(grid_size), range(grid_size)))
        for key in item.keys():
            array = item[key]
            for i, j in indexes:
                start_i = i * chip_size
                start_j = j * chip_size
                dst = f'{patch_path}/{(start_i,start_j)}'
                os.makedirs(dst, exist_ok=True)
                if key in ['chip', 'label', 'lr', 'hr']:
                    patch_slice = array[
                        ...,
                        start_i: start_i + chip_size,
                        start_j: start_j + chip_size,
                    ]
                np.savez(f'{dst}/{key}.npz', patch_slice)

    def prepare_data(self):
        if self.generate_cache:
            logger.info(
                f'Getting files from zarr to create cache for chips of size {self.cache_chip_size}',
            )
            group = zarr.open_consolidated(self.zarr_root)
            paths = []
            for key in group.keys():
                paths.extend(
                    [
                        f'{self.zarr_root}/{key}/{patch}'
                        for patch in group[key].keys()
                        if patch != 'timestamps'
                    ],
                )
            logger.info(
                f'Creating cache with {self.cache_jobs} jobs from {len(paths)} patches.',
            )
            logger.debug(f'Showing 5 paths samples: {paths[:5]}')
            res = mParallel(n_jobs=self.cache_jobs, verbose=30)(
                delayed(self.store_slices)(p) for p in paths
            )
            res = np.array(res)
            logger.info(f'Correct patches: {(res==1).sum()}')
            logger.info(f'Filtered patches: {(res==0).sum()}')
            logger.info(f'Discarded by loading error patches: {(res==-1).sum()}')
            self.chip_files = glob(f'{self.cache_path}/**/chip.npz', recursive=True)

    def setup(self, stage=None):
        # this is called for each GPU
        self.full_dataset = SentinelTimeSeriesCacheDataset(
            chip_files=self.chip_files, transform=self.transforms,
        )

        self.train_dataset, self.val_dataset, _ = torch.utils.data.random_split(
            self.full_dataset,
            [int(0.8 * len(self.chip_files)), int(0.19 * len(self.chip_files)), int(0.01 * len(self.chip_files))],
            generator=torch.Generator().manual_seed(42),
        )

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
