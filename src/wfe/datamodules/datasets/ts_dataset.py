from datetime import datetime
from typing import Callable

import dask.array as da
import gcsfs
import numpy as np
import pandas as pd
import torch
import zarr
from gcsfs.mapping import GCSMap
from torch.utils.data import Dataset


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


def get_zarr_arrays_by_name(name, zarr_group):
    return list(filter(lambda item: item[0] == name, zarr_group.arrays(recurse=True)))


def get_tile_from_zarr_array(zarr_array):
    return zarr_array.name.split('/')[1]


def convert_timestamps_to_dates(timestamps: np.ndarray) -> np.ndarray:
    return np.array(
        list(map(lambda x: datetime.strptime(x, '%Y-%m-%d %H:%M:%S.%f'), timestamps)),
    )


class SentinelTimeSeriesDataset(Dataset):
    """A dataset that returns a dask time-cube."""

    def __init__(self, root_dir: str, transform: Callable = None, token: str = None):
        super().__init__()
        self.root_dir = root_dir

        if 'gcs://' in self.root_dir:
            # Need to change spawn method in order to work
            torch.multiprocessing.set_start_method('spawn', force=True)
            gcs = gcsfs.GCSFileSystem(token=token, skip_instance_cache=True)
            self.zarr_root = zarr.open_consolidated(GCSMap(self.root_dir, gcs=gcs))
        else:
            self.zarr_root = zarr.open_consolidated(self.root_dir)

        self.patches = get_zarr_arrays_by_name('data', self.zarr_root)
        self.percentiles = get_zarr_arrays_by_name('percentiles_0to100_5incr', self.zarr_root)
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
            'patch': da.from_zarr(patch),  # dask
            'perc': percentile[:],
            'mask': mask[:],  # numpy
            'timestamps': timestamps,  # numpy
        }

        if self.transform:
            sample = self.transform(sample)

        return sample

    def __len__(self):
        return len(self.patches)
