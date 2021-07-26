from typing import Callable
from typing import List
from typing import Optional

#import dask.array as da
import gcsfs
import numpy as np
import pandas as pd
from gcsfs import GCSMap
from torch.utils.data import Dataset
from wfe.datamodules.datasets.utils import convert_timestamps_to_dates
import zarr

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

        df = pd.read_csv(self._csv_file)
        self._path_and_slices = df.values

        self._gcs = gcsfs.GCSFileSystem(token=token)

        self.transform = transform

    def read_slice(self, path, slice_start):
        mask_path = 'mask'.join(path.rsplit('data', 1))
        perc_path = 'percentiles_0to100_5incr'.join(path.rsplit('data', 1))
        timestamps_path = '/'.join(path.split('/')[:-2]) + '/timestamps'
        if 'gcs://' in path:
            patch = da.from_zarr(GCSMap(path, gcs=self._gcs))
            mask = da.from_zarr(GCSMap(mask_path, gcs=self._gcs))
            timestamps = da.from_zarr(GCSMap(timestamps_path, gcs=self._gcs))
            perc = da.from_zarr(GCSMap(perc_path, gcs=self._gcs))
        else:
            patch = da.from_zarr(path)
            mask = da.from_zarr(mask_path)
            timestamps = da.from_zarr(timestamps_path)
            perc = da.from_zarr(perc_path)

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
            'perc': perc.compute(),
        }

    def __getitem__(self, index: int):
        path, slice_start = self._path_and_slices[index]

        sample = self.read_slice(path, eval(slice_start))

        if self.transform:
            sample = self.transform(sample)

        return sample

    def __len__(self):
        return len(self._path_and_slices)


class SentinelTimeSeriesCSVDatasetLabels(Dataset):
    def __init__(
        self,
        csv_file: str,
        chip_size: int,
        labels_base_path: str,
        transform: Optional[Callable] = None,
        token: Optional[str] = None,
        tile_names: List[str] = None,
    ):

        super().__init__()
        self._csv_file = csv_file
        self._chip_size = chip_size

        df = pd.read_csv(self._csv_file)

        if tile_names is not None:
            df['tile_name'] = [i.split('/')[-3] for i in df['path'].values]
            df['patch_id'] = [i.split('/')[-2] for i in df['path'].values]
            df = df[df.tile_name.isin(tile_names)]

        self._path_and_chips = df.values

        self._gcs = gcsfs.GCSFileSystem(token=token)

        self.transform = transform
        self._labels_base_path = labels_base_path
        self.cache = LRUCache(max_capacity=1000)

    def read_chip(self, path, chip_start, patch_id):
        mask_path = 'mask'.join(path.rsplit('data', 1))
        perc_path = 'percentiles_0to100_5incr'.join(path.rsplit('data', 1))
        timestamps_path = '/'.join(path.split('/')[:-2]) + '/timestamps'
        path_label = self._labels_base_path + path.split('/')[-2]

        if 'gcs://' in path:
            chip = da.from_zarr(GCSMap(path, gcs=self._gcs))
            mask = da.from_zarr(GCSMap(mask_path, gcs=self._gcs))
            timestamps = da.from_zarr(GCSMap(timestamps_path, gcs=self._gcs))
            label = da.from_zarr(GCSMap(path_label))
            perc = da.from_zarr(GCSMap(perc_path))
        else:
            chip = da.from_zarr(path)
            mask = da.from_zarr(mask_path)
            timestamps = da.from_zarr(timestamps_path)
            label = da.from_zarr(path_label)
            perc = da.from_zarr(perc_path)
            
        chip = chip[
            :,
            :,
            chip_start[0]: chip_start[0] + self._chip_size,
            chip_start[1]: chip_start[1] + self._chip_size,
        ]

        label = label[
            chip_start[0]: chip_start[0] + self._chip_size,
            chip_start[1]: chip_start[1] + self._chip_size,
        ]

        return {
            'label': label.compute().astype(np.int16),
            'chip': chip,
            'mask': mask,
            'perc': perc.compute().astype(np.float32),
            'timestamps': convert_timestamps_to_dates(timestamps.compute()),
            'chip_start': f'{chip_start[0]}:{chip_start[1]}',
            'patch_id': patch_id
        }


    def __getitem__(self, index: int):
        path, chip_start, tile_name, patch_id = self._path_and_chips[index]

        sample = self.read_chip(path, eval(chip_start), patch_id)

        if self.transform:
            sample = self.transform(sample)

        return sample

    def __len__(self):
        return len(self._path_and_chips)
