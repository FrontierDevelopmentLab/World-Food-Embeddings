import itertools
import os
from itertools import zip_longest
from typing import Callable
from typing import Iterable
from typing import List
from typing import Optional
from typing import Tuple

import dask.array as da
import fsspec
import gcsfs
import numpy as np
import pandas as pd
import torch
from loguru import logger
from torch.utils.data import Dataset
from torch.utils.data import IterableDataset
from wfe.datamodules.datasets.utils import convert_timestamps_to_dates
from wfe.datamodules.datasets.utils import get_tile_from_zarr_array
from wfe.datamodules.datasets.utils import get_zarr_arrays_by_name
from wfe.datamodules.datasets.utils import open_zarr_group
RGB_BANDS = ['B4', 'B3', 'B2']
S2_MEAN = np.array(
    [
        1677.0,
        1368.0,
        1175.0,
        1016.0,
        1287.0,
        2023.0,
        2325.0,
        2294.0,
        0.0,
        995.0,
        1587.0,
        1010.0,
        0.0,
        0.0,
    ],
)
S2_STD = np.array(
    [
        600.0,
        627.0,
        595.0,
        714.0,
        742.0,
        1054.0,
        1256.0,
        1290.0,
        1.0,
        623.0,
        932.0,
        716.0,
        1.0,
        1.0,
    ],
)


def save_sample(sample, path):
    os.makedirs(path, exist_ok=True)
    torch.save(sample, f'{path}/tensor.pt')


def load_sample(path):
    try:
        tensor = torch.load(f'{path}/tensor.pt')
        return tensor
    except Exception:
        return None


def normalize_path(path):
    return '/'.join(path.split('//')[1].split('/')[1:-1])


class SentinelTimeSeriesCSVDataset(Dataset):
    def __init__(
        self,
        csv_file: str,
        chip_size: int,
        split: str,
        transform: Optional[Callable] = None,
        token: Optional[str] = None,
        cache_path: str = None,
    ):
        """A dataset to read chips from a given CSV file

        Args:
            csv_file (str): The path to the csv file with columns path | chip_start
            chip_size (int): The size of the chip. Ex: 128
            labels_base_path (str): The base path from where to extract the labels
            transform (Optional[Callable], optional): List of transformations. Defaults to None.
            token (Optional[str], optional): If using GCP the .json with auths. Defaults to None.
        """

        super().__init__()
        self._csv_file = csv_file
        self._chip_size = chip_size
        self._df = pd.read_csv(self._csv_file)
        self._df = self._df[self._df['split'] == split]
        self._token = token
        self._cache_path = cache_path
        self.transform = transform

    def per_worker_init(self, n_workers: int = 1) -> None:
        fsspec.asyn.iothread[0] = None
        fsspec.asyn.loop[0] = None
        """Called by worker_init_fn on each copy of SentinelTimeSeriesCSVDataset
        after the worker process has been spawned."""
        self._gcs = gcsfs.GCSFileSystem(access='read_only', token=self._token)

    def load_array(self, path: str):
        if 'gcs://' in path:
            try:
                da_array = da.from_zarr(self._gcs.get_mapper(path))
            except Exception:
                logger.debug(f'FAIL LOADING {path}')
        else:
            da_array = da.from_zarr(path)
        return da_array

    def read_chip(self, index: int) -> dict:
        """Read a chip (including mask, labels, perc and timestamps)
           from a zarr file at a given position

        Args:
            path (str): Patch from where to extract the chip.
            chip_start (int): The index in pixel coordinates

        Returns:
            [dict]: A dictionary with chip, labels, timestamps, mask and percs
        """
        item = {}
        df_row = self._df.iloc[index]
        chip_start = eval(df_row['chip_start'])
        if 'label_path' in self._df.columns:
            label = self.load_array(df_row['label_path'])
            item['label'] = label[
                chip_start[0]: chip_start[0] + self._chip_size,
                chip_start[1]: chip_start[1] + self._chip_size,
            ]

        chip = self.load_array(df_row['chip_path'])
        item['chip'] = chip[
            :,
            :,
            chip_start[0]: chip_start[0] + self._chip_size,
            chip_start[1]: chip_start[1] + self._chip_size,
        ]

        mask_path = 'mask'.join(df_row['chip_path'].rsplit('data', 1))
        perc_path = 'percentiles_0to100_5incr'.join(
            df_row['chip_path'].rsplit('data', 1),
        )
        timestamps_path = '/'.join(df_row['chip_path'].split('/')[:-2]) + '/timestamps'

        item['mask'] = self.load_array(mask_path)
        item['perc'] = self.load_array(perc_path)
        item['timestamps'] = convert_timestamps_to_dates(
            self.load_array(timestamps_path).compute(),
        )
        item['patch_id'] = df_row['patch_id']
        item['chip_start'] = df_row['chip_start']
        return item

    def __getitem__(self, index):
        row = self._df.iloc[index]
        if self._cache_path is not None:
            cache_path = f'{self._cache_path}/{normalize_path(row.chip_path)}/{eval(row.chip_start)}'

            # Try to read from cache
            sample = load_sample(cache_path)
            # if there is no sample cached, read it and save it.
            if sample is None:
                sample = self.read_chip(index)
                if self.transform:
                    sample = self.transform(sample)
                save_sample(sample, cache_path)
        else:
            sample = self.read_chip(index)
            if self.transform:
                sample = self.transform(sample)
        return sample

    def __len__(self):
        return len(self._df)


class SentinelTimeSeriesCSVIterableDataset(IterableDataset):
    def __init__(
        self,
        csv_file: str,
        chip_size: int,
        split: str,
        transform: Optional[Callable] = None,
        token: Optional[str] = None,
        cache_path: str = None,
    ):
        """A dataset to read chips from a given CSV file

        Args:
            csv_file (str): The path to the csv file with columns path | chip_start
            chip_size (int): The size of the chip. Ex: 128
            labels_base_path (str): The base path from where to extract the labels
            transform (Optional[Callable], optional): List of transformations. Defaults to None.
            token (Optional[str], optional): If using GCP the .json with auths. Defaults to None.
        """

        super().__init__()
        self._csv_file = csv_file
        self._chip_size = chip_size
        self._df = pd.read_csv(self._csv_file)
        self._df = self._df[self._df['split'] == split]
        self._token = token
        self._cache_path = cache_path
        self.transform = transform

    def per_worker_init(self, n_workers: int = 1) -> None:
        fsspec.asyn.iothread[0] = None
        fsspec.asyn.loop[0] = None
        """Called by worker_init_fn on each copy of SentinelTimeSeriesCSVDataset
        after the worker process has been spawned."""
        self._gcs = gcsfs.GCSFileSystem(access='read_only', token=self._token)

        self.n_samples_per_epoch_per_worker = len(self._df) // n_workers
        # Each worker must have a different seed for its random number generator.
        # Otherwise all the workers will output exactly the same data!
        seed = torch.initial_seed()
        self.rng = np.random.default_rng(seed=seed)

    def load_array(self, path: str):
        if 'gcs://' in path:
            try:
                da_array = da.from_zarr(self._gcs.get_mapper(path))
            except Exception:
                logger.debug(f'FAIL LOADING {path}')
        else:
            da_array = da.from_zarr(path)
        return da_array

    def read_chip(self, index: int) -> dict:
        """Read a chip (including mask, labels, perc and timestamps)
           from a zarr file at a given position

        Args:
            path (str): Patch from where to extract the chip.
            chip_start (int): The index in pixel coordinates

        Returns:
            [dict]: A dictionary with chip, labels, timestamps, mask and percs
        """
        item = {}
        df_row = self._df.iloc[index]
        chip_start = eval(df_row['chip_start'])
        if 'label_path' in self._df.columns:
            label = self.load_array(df_row['label_path'])
            item['label'] = label[
                chip_start[0]: chip_start[0] + self._chip_size,
                chip_start[1]: chip_start[1] + self._chip_size,
            ]

        chip = self.load_array(df_row['chip_path'])
        item['chip'] = chip[
            :,
            :,
            chip_start[0]: chip_start[0] + self._chip_size,
            chip_start[1]: chip_start[1] + self._chip_size,
        ]

        mask_path = 'mask'.join(df_row['chip_path'].rsplit('data', 1))
        perc_path = 'percentiles_0to100_5incr'.join(
            df_row['chip_path'].rsplit('data', 1),
        )
        timestamps_path = '/'.join(df_row['chip_path'].split('/')[:-2]) + '/timestamps'

        item['mask'] = self.load_array(mask_path)
        item['perc'] = self.load_array(perc_path)
        item['timestamps'] = convert_timestamps_to_dates(
            self.load_array(timestamps_path).compute(),
        )
        item['patch_id'] = df_row['patch_id']
        item['chip_start'] = df_row['chip_start']
        return item

    def __iter__(self):
        for _ in range(self.n_samples_per_epoch_per_worker):
            index = self.rng.integers(low=0, high=len(self._df), dtype=np.uint32)
            row = self._df.iloc[index]
            if self._cache_path is not None:
                cache_path = f'{self._cache_path}/{normalize_path(row.chip_path)}/{eval(row.chip_start)}'

                # Try to read from cache
                sample = load_sample(cache_path)
                # if there is no sample cached, read it and save it.
                if sample is None:
                    sample = self.read_chip(index)
                    if self.transform:
                        sample = self.transform(sample)
                    save_sample(sample, cache_path)
            else:
                sample = self.read_chip(index)
                if self.transform:
                    sample = self.transform(sample)
            yield sample
    #     sample = self.read_chip(index)

    #     if self.transform:
    #         sample = self.transform(sample)

    #     return sample

    # def __len__(self):
    #     return self.n_samples_per_epoch_per_worker


class SentinelTimeSeriesDataset(Dataset):
    """A dataset that returns a dask time-cube."""

    def __init__(
        self,
        root_dir: str,
        transform: Optional[Callable] = None,
        token: Optional[str] = None,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.zarr_root = open_zarr_group(self.root_dir, token)

        self.patches = get_zarr_arrays_by_name('data', self.zarr_root)
        self.percentiles = get_zarr_arrays_by_name(
            'percentiles_0to100_5incr_nochunks',
            self.zarr_root,
        )
        self.masks = get_zarr_arrays_by_name('mask', self.zarr_root)
        self.transform = transform

        # Creates a tile timestamps dict {tile_name: [ time1, time2, ..., timeN]}
        self.timestamps_dict = {
            get_tile_from_zarr_array(item[1]): pd.DatetimeIndex(
                convert_timestamps_to_dates(item[1][:]),
            )
            for item in get_zarr_arrays_by_name('timestamps', self.zarr_root)
        }

    def __getitem__(self, index: int):
        patch = self.patches[index][1]
        mask = self.masks[index][1]
        percentile = self.percentiles[index][1]
        tile = get_tile_from_zarr_array(patch)
        timestamps = self.timestamps_dict[tile]

        sample = {
            'chip': da.from_zarr(patch),
            'perc': da.from_zarr(percentile),
            'mask': da.from_zarr(mask),
            'timestamps': timestamps,  # numpy
        }

        if self.transform:
            sample = self.transform(sample)

        return sample

    def __len__(self):
        return len(self.patches)


class CSVDatasetBuilder:
    def __init__(
        self,
        zarr_root_dirs: List[str],
        zarr_labels_root_dirs: List[str] = None,
        zarr_patch_size: int = 1000,
        chip_size: int = 224,
        split: Tuple[int, int, int] = (70, 20, 10),
        shuffle: bool = True,
        token: Optional[str] = None,
    ):
        self._zarr_root_dirs = zarr_root_dirs
        self._zarr_patch_size = zarr_patch_size
        self._chip_size = chip_size
        self._factor = self._zarr_patch_size // self._chip_size
        self._slice_indexes = list(
            itertools.product(
                range(0, self._zarr_patch_size - self._chip_size + 1, self._chip_size),
                range(0, self._zarr_patch_size - self._chip_size + 1, self._chip_size),
            ),
        )
        self._shuffle = shuffle
        self._zarr_labels_root_dirs = zarr_labels_root_dirs
        self._groups = [open_zarr_group(root_dir, token) for root_dir in zarr_root_dirs]
        self._split = split
        self._patches = itertools.chain(*self._create_patch_gen())

    def save_csv(self, output: str) -> pd.DataFrame:
        if self._zarr_labels_root_dirs:
            cols = ['chip_path', 'label_path', 'chip_start']
        else:
            cols = ['chip_path', 'chip_start']
        df = pd.DataFrame(self._patches, columns=cols)
        df['patch_id'] = [i.split('/')[-2] for i in df.chip_path.values]

        i1 = int(self._split[0] / 100 * len(df))
        i2 = int(1 - (self._split[2] / 100) * len(df))
        if self._shuffle:
            train, val, test = np.split(
                df.sample(frac=1, random_state=42), [i1, i2],
            )
        else:
            train = df.iloc[:i1]
            val = df.iloc[i1:i2]
            test = df.iloc[i2:]

        train['split'] = 'train'
        val['split'] = 'val'
        test['split'] = 'test'

        df = pd.concat([train, val, test])
        df.to_csv(output, index=False)
        return df

    def _create_patch_gen(self) -> Iterable[Iterable]:
        """This methods creates a generator that takes every patch and
        assigns a pixel coord to it. Ex: ('/18QUF/18QUF_6_9/data', (900, 400))

        Returns:
            [Iterable]: a generator of Generator of lists of tuples for each group
                                        Ex:
                                        [[('JAMAICA/18QUF/18QUF_6_9/data', (900, 400)), ...],
                                        [('UK/18QUF/18QUF_6_9/data', (900, 400)), ...]]

        """

        patch_generators = (
            self._patch_path_slices_gen(i, item[1].name)
            for i, g in enumerate(self._groups)
            for item in get_zarr_arrays_by_name('data', g)
        )
        return patch_generators

    def _patch_path_slices_gen(self, root_index: int, zarr_array_name: str):
        """Generator of patch slices for each zarr_root and array.


        Args:
            root_index (int): The index of the zarr dataset
            zarr_array_name (str): the zarr array name. Ex: "data"

        Returns:
            [type]: a generator with all the slices for the given zarr array
        """

        patches = [
            f'{self._zarr_root_dirs[root_index]}{zarr_array_name}',
        ] * self._factor ** 2

        if self._zarr_labels_root_dirs:
            labels = [
                f"{self._zarr_labels_root_dirs[root_index]}/{zarr_array_name.split('/')[2]}",
            ] * self._factor ** 2
            chips = zip_longest(
                patches,
                labels,
                self._slice_indexes,
            )
        else:
            chips = zip_longest(
                patches,
                self._slice_indexes,
            )

        return chips
