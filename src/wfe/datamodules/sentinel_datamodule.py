import os
from glob import glob
from itertools import product
from typing import Any
from typing import Optional
from typing import Tuple

import dask.array as da
import numpy as np
import geopandas as gpd
import torch
import zarr
import pickle
from joblib import delayed
from loguru import logger
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from wfe.data.utils import mParallel
from wfe.datamodules.datasets.sentinel_datasets import SentinelTimeSeriesDataset
from wfe.datamodules.datasets.utils import convert_timestamps_to_dates


class PatchGeometry:
    """
    class to compute the coordinates of chips within a patch
    """
    
    @classmethod
    def from_patchid(cls, region_patches, patch_id, patch_size, chip_size):
        if region_patches is None:
            return None

        patch_region = region_patches[region_patches.patch_id==patch_id]
        if len(patch_region)>0:
            return cls(patch_region.iloc[0].geometry, patch_size, chip_size)
    
    def __init__(self, geometry, patch_size, chip_size):
        self.geometry = geometry
        self.patch_size = patch_size
        self.chip_size = chip_size
        
        c = np.r_[list(geometry.boundary.coords)]
        # compute the nw and se corners of the patch
        self.nw = np.r_[np.max(c[:,1]), np.min(c[:,0])] # nw is max lat and min lon
        self.se = np.r_[np.min(c[:,1]), np.max(c[:,0])] # se is min lat and max lon
        # compute how much lat and lon each chip occupies
        self.dlat = (self.nw[0] - self.se[0]) / (patch_size//chip_size)
        self.dlon = (self.se[1] - self.nw[1]) / (patch_size//chip_size)
        
    def get_chip_center(self, i, j):
        # i,j: chip count in lat and lon within the patch
        # returns the lat/lon of the i,j chip center
        cc = self.nw + np.r_[[-self.dlat * (i+0.5),  self.dlon * (j+0.5) ]] # center point of the chip
        return cc

    def get_chip_corners(self, i, j):
        # i,j: chip count in lat and lon within the patch
        # returns the lat/lon of the i,j chip center
        nw = self.nw + np.r_[[-self.dlat * i,  self.dlon * j ]] # center point of the chip
        se = self.nw + np.r_[[-self.dlat * (i+1),  self.dlon * (j+1) ]] # center point of the chip
        return nw,se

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
        cache_zero_filter: Optional[float] = 0.99,
        cache_jobs: Optional[int] = 10,
        zarr_root: Optional[str] = None,
        zarr_labels_root: Optional[str] = None,
        split: Tuple[int, int, int] = (80, 20, 0),
        seed: int = 46
    ):
        """Sentinel 2 data module.
        It creates a cache from bucket using prepare_data() method.

        Args:
            transforms (Any, optional): Transforms to apply after loading from cache. Defaults to None.
            batch_size (int, optional): dm batch size. Defaults to 32.
            num_workers (int, optional): Num of workers for the dm. Defaults to 16.
            cache_path (Optional[str], optional): cache path. Defaults to None.
            generate_cache (bool, optional): Set to true if you want to generarte new cache. Defaults to False.
            cache_chip_size (Optional[int], optional): The target chip size to store in cache (ex: 100). Defaults to None.
            cache_preprocess (Optional[Any], optional): The preprocess transforms to apply before caching. Defaults to None.
            cache_zero_filter (Optional[float], optional): A filter to discard bucket patches with perc of zeros
                                                         0.95 means discard all patches that has more than 5% of zero values. Defaults to 0.95.
            cache_jobs (Optional[int], optional): Number of joblib jobs to use at cache creation time. Defaults to 10.
            zarr_root (Optional[str], optional): The zarr root in bucket the patche are. Defaults to None.
            zarr_labels_root (Optional[str], optional): The zarr labels root. Defaults to None.
            split (Tuple[int,int,int]): The dataset split in train,val,test.
            seed (int): seed for random split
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
        self.region_patches = None # to be populated in prepare if it exists
        self.split = split
        self.seed = seed
        if not self.generate_cache:
            self.chip_files = glob(f'{self.cache_path}/**/chip.npz', recursive=True)

    def normalize_path(self, path: str) -> str:
        """Normalize a bucket path

        Args:
            path (str): the bucket pat. ex: gs://bucket/foo/bar

        Returns:
            [str]: the normalized path ex: foo/bar
        """

        return '/'.join(path.split('//')[1].split('/')[1:])

    def store_slices(self, path: str):
        """Apply zeros filter and store slices from a given patch bucket path

        Args:
            path (str): the bucket path for that patch

        Returns:
            [type]: 1 if correctly stored slices
                    0 if filtered by zeros
                    -1 if errors
        """
        try:
            patch_path = f'{self.cache_path}/{self.normalize_path(path)}'
            assert self.cache_preprocess is not None
            sample = self.cache_preprocess(self.create_item_from_zarr(path))
            array = sample['chip']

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

    def save_slices(self, patch_size, chip_size, item, patch_path):
        """Performs the actual slices of chip_size from the given patch
        and store every single slice in the local cache as npz compressed

        Args:
            patch_size ([type]): the original patch size. Ex:1000
            chip_size ([type]): the cache chip size. Ex: 100
            item ([type]): the item that will be sliced
            patch_path ([type]): the normalized patch path where to store the slices
        """
        grid_size = patch_size // chip_size
        patch_id = patch_path.split("/")[-1]

        # patch geometry to compute chips coordinates
        patch_geometry = PatchGeometry.from_patchid(self.region_patches, patch_id, patch_size, chip_size)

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
                    np.savez_compressed(f'{dst}/{key}.npz', patch_slice)
                elif key=='timestamps':            
                    np.savez_compressed(f'{dst}/{key}.npz', item[key])

                # builds metadata for this chip
                chip_metadata = {
                                  'patch_id': patch_id,
                                  'chip_id': f'{(start_i, start_j)}',
                                  'patch_size': patch_size,
                                  'chip_size': chip_size,
                                  'grid_size': grid_size
                                }

                if patch_geometry is not None:
                    chip_metadata['center_latlon'] = patch_geometry.get_chip_center(i,j)
                    nw,se = patch_geometry.get_chip_corners(i,j)
                    chip_metadata['corners'] = {'nw': nw, 'se': se}

                with open(f'{dst}/metadata.pkl', 'wb') as f:
                    pickle.dump(chip_metadata, f)


    def create_item_from_zarr(self, path: str) -> dict:
        """Given a patch path in bucket create an item
        including mask, perc, labels and chip

        Args:
            path (str): patch bucket path

        Returns:
            [dict]: a dictionary of dask arrays
        """
        chip = da.from_zarr(f'{path}/data')
        item = {}
        item['chip'] = chip

        if self.zarr_labels_root is not None:            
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

    def prepare_data(self):
        """This method is run only once. If generate_cache is set
        to True, it will create a cache on local disk, otherwise it will do
        nothing.
        """
        if self.generate_cache:
            logger.info(
                f'Getting files from zarr to create cache for chips of size {self.cache_chip_size}',
            )
            group = zarr.open_consolidated(self.zarr_root)
            paths = []

            try:
                self.region_patches = gpd.read_file((self.zarr_root+"/region_patches.gpkg").replace("gcs", "gs"))
                logger.info("loaded region patches")
            except Exception as e:
                logger.info("could not load region patches "+str(e))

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
        """This method is called N times (N being the number of GPUS)

        Args:
            stage ([type], optional): pl stage. Defaults to None.
        """
        self.full_dataset = SentinelTimeSeriesDataset(
            chip_files=self.chip_files,
            transform=self.transforms,
        )

        self.train_dataset, self.val_dataset, _ = torch.utils.data.random_split(
            self.full_dataset,
            [
                int(self.split[0] / 100 * len(self.chip_files)),
                int(self.split[1] / 100 * len(self.chip_files)),
                int(self.split[2] / 100 * len(self.chip_files)),
            ],
            generator=torch.Generator().manual_seed(self.seed),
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
