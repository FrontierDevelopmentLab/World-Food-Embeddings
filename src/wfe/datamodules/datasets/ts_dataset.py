from typing import Callable
from typing import Optional

import dask.array as da
import numpy as np
import pandas as pd
import zarr
from torch.utils.data import Dataset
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


class SentinelTimeSeriesDataset(Dataset):
    """A dataset that returns a dask time-cube."""

    def __init__(self, root_dir: str, transform: Optional[Callable] = None, token: Optional[str] = None):
        super().__init__()
        self.root_dir = root_dir
        self.zarr_root = zarr.open(self.root_dir)
        # self.zarr_root = open_zarr_group(self.root_dir, token)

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
            'chip': da.from_zarr(patch),  # dask
            'perc': percentile[:],
            'mask': mask[:],  # numpy
            'timestamps': timestamps,  # numpy
        }

        if self.transform:
            sample = self.transform(sample)

        return sample

    def __len__(self):
        return len(self.patches)
