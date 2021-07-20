import csv
from typing import Callable
from typing import Optional

import dask.array as da
import gcsfs
import numpy as np
from gcsfs import GCSMap
from torch.utils.data import Dataset
from wfe.datamodules.datasets.utils import convert_timestamps_to_dates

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


class SentinelTimeSeriesCSVDataset(Dataset):
    """A dataset that returns a dask time-cube."""

    def __init__(
        self,
        csv_file: str,
        patch_size: int,
        transform: Optional[Callable] = None,
        token: Optional[str] = None,
    ):
        """Init Dataset

        Args:
            csv_file (str): path to csv file containing path|slices
            transform (Optional[Callable], optional): Transforms to apply. Defaults to None.
            token (Optional[str], optional): gcp bucket token. Defaults to None.
        """
        super().__init__()
        self._csv_file = csv_file
        self._patch_size = patch_size
        with open(self._csv_file, newline='') as csvfile:
            reader = csv.DictReader(csvfile)
            self._path_and_slices = list(reader)

        self._gcs = gcsfs.GCSFileSystem(token=token)

        self.transform = transform

    def read_slice(self, path, slice_start):
        mask_path = 'mask'.join(path.rsplit('data', 1))
        timestamps_path = '/'.join(path.split('/')[:-2]) + '/timestamps'
        print(timestamps_path)
        if 'gcs://' in path:
            patch = da.from_zarr(GCSMap(path, gcs=self._gcs))
            mask = da.from_zarr(GCSMap(mask_path, gcs=self._gcs))
            timestamps = da.from_zarr(GCSMap(timestamps_path, gcs=self._gcs))
        else:
            patch = da.from_zarr(path)
            mask = da.from_zarr(mask_path)
            timestamps = da.from_zarr(timestamps_path)

        patch = patch[
            :,
            :,
            slice_start[0]: slice_start[0] + self._patch_size,
            slice_start[1]: slice_start[1] + self._patch_size,
        ]

        return {
            'patch': patch,
            'mask': mask.compute(),
            'timestamps': convert_timestamps_to_dates(timestamps.compute()),
        }

    def __getitem__(self, index: int):
        path_and_slice = self._path_and_slices[index]

        path = path_and_slice['path']
        slice_start = eval(path_and_slice['slice_start'])

        sample = self.read_slice(path, slice_start)

        if self.transform:
            sample = self.transform(sample)

        return sample

    def __len__(self):
        return len(self._path_and_slices)
