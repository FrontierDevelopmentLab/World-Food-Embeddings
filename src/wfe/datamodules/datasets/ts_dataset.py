from datetime import datetime
from typing import Callable

import dask.array as da
import gcsfs
import numpy as np
import zarr
from gcsfs.mapping import GCSMap
from torch.utils.data import Dataset


RGB_BANDS = ['B4', 'B3', 'B2']
S2_MEAN = np.array(
    [
        1569.42617916,
        1279.67818195,
        1097.82581959,
        875.06040827,
        1070.04301791,
        1876.19734811,
        2265.56851607,
        2164.69878741,
        0.0,
        525.76344662,
        1436.3389411,
        800.88451215,
        0.0,
        0.0,
    ],
)
S2_STD = np.array(
    [
        820.75678157,
        903.4562601,
        926.4952618,
        1047.31356983,
        1048.54427461,
        1338.30699614,
        1576.39512207,
        1543.75883541,
        0.0,
        489.49944435,
        1170.42546862,
        834.08253005,
        0.0,
        0.0,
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
            gcsfs.GCSFileSystem(token=token)
            self.zarr_root = zarr.open_consolidated(GCSMap(self.root_dir))
        else:
            self.zarr_root = zarr.open_consolidated(self.root_dir)

        self.patches = get_zarr_arrays_by_name('data', self.zarr_root)
        self.masks = get_zarr_arrays_by_name('mask', self.zarr_root)
        self.transform = transform

        # Creates a tile timestamps dict {tile_name: [ time1, time2, ..., timeN]}
        self.timestamps_dict = {
            get_tile_from_zarr_array(item[1]): convert_timestamps_to_dates(item[1][:])
            for item in get_zarr_arrays_by_name('timestamps', self.zarr_root)
        }

    def __getitem__(self, index: int):
        patch = self.patches[index][1]
        mask = self.masks[index][1]
        tile = get_tile_from_zarr_array(patch)
        timestamps = self.timestamps_dict[tile]

        sample = {
            'patch': da.from_zarr(patch),  # dask
            'mask': mask[:],  # numpy
            'timestamps': timestamps,  # numpy
        }

        if self.transform:
            sample = self.transform(sample)

        return sample

    def __len__(self):
        return len(self.patches)
