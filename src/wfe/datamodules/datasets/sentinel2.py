import itertools
from itertools import zip_longest
from typing import Callable
from typing import Iterable
from typing import List
from typing import Optional
from typing import Tuple

import dask.array as da
import gcsfs
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from wfe.datamodules.datasets.utils import convert_timestamps_to_dates
from wfe.datamodules.datasets.utils import get_tile_from_zarr_array
from wfe.datamodules.datasets.utils import get_zarr_arrays_by_name
from wfe.datamodules.datasets.utils import open_zarr_group
# import dask.array as da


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
    def __init__(
        self,
        csv_file: str,
        chip_size: int,
        labels_base_path: str,
        tile_names: List[str] = None,
        transform: Optional[Callable] = None,
        token: Optional[str] = None,
    ):
        """A dataset to read chips from a given CSV file

        Args:
            csv_file (str): The path to the csv file with columns path | chip_start
            chip_size (int): The size of the chip. Ex: 128
            labels_base_path (str): The base path from where to extract the labels
            tile_names (List[str], optional): Chips from just these tiles will be extracted. Defaults to None.
            transform (Optional[Callable], optional): List of transformations. Defaults to None.
            token (Optional[str], optional): If using GCP the .json with auths. Defaults to None.
        """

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

    def read_chip(self, path: str, chip_start: Tuple[int, int]) -> dict:
        """Read a chip (including mask, labels, perc and timestamps)
           from a zarr file at a given position

        Args:
            path (str): Patch from where to extract the chip.
            chip_start (int): The index in pixel coordinates

        Returns:
            [dict]: A dictionary with chip, labels, timestamps, mask and percs
        """

        mask_path = 'mask'.join(path.rsplit('data', 1))
        perc_path = 'percentiles_0to100_5incr'.join(path.rsplit('data', 1))
        timestamps_path = '/'.join(path.split('/')[:-2]) + '/timestamps'
        label_path = self._labels_base_path + path.split('/')[-2]

        if 'gcs://' in path:
            chip = da.from_zarr(self._gcs.get_mapper(path))
            mask = da.from_zarr(self._gcs.get_mapper(mask_path))
            timestamps = da.from_zarr(self._gcs.get_mapper(timestamps_path))
            label = da.from_zarr(self._gcs.get_mapper(label_path))
            perc = da.from_zarr(self._gcs.get_mapper(perc_path))
        else:
            chip = da.from_zarr(path)
            mask = da.from_zarr(mask_path)
            timestamps = da.from_zarr(timestamps_path)
            label = da.from_zarr(label_path)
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
            'label': label,
            'chip': chip,
            'mask': mask,
            'perc': perc,
            'timestamps': convert_timestamps_to_dates(timestamps.compute()),
        }

    def __getitem__(self, index: int):
        path, chip_start, _, _ = self._path_and_chips[index]

        sample = self.read_chip(path, eval(chip_start))

        if self.transform:
            sample = self.transform(sample)

        return sample

    def __len__(self):
        return len(self._path_and_chips)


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
            'percentiles_0to100_5incr', self.zarr_root,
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
        dataset_root_dirs: List[str],
        source_patch_size: int,
        target_patch_size: int,
        token: Optional[str] = None,
    ):
        self._dataset_root_dirs = dataset_root_dirs
        self._source_patch_size = source_patch_size
        self._target_patch_size = target_patch_size
        self._factor = self._source_patch_size // self._target_patch_size
        self._slice_indexes = list(
            itertools.product(
                range(0, self._source_patch_size, self._target_patch_size),
                range(0, self._source_patch_size, self._target_patch_size),
            ),
        )
        self._groups = [
            open_zarr_group(root_dir, token) for root_dir in dataset_root_dirs
        ]

        self._patches = itertools.chain(*self._create_patch_gen())

    def save_csv(self, output: str) -> pd.DataFrame:
        df = pd.DataFrame(self._patches, columns=['path', 'slice_start'])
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
            self._patch_path_slices_gen(item[1], i)
            for i, g in enumerate(self._groups)
            for item in get_zarr_arrays_by_name('data', g)
        )
        return patch_generators

    def _patch_path_slices_gen(self, zarr_array, root_index):
        return zip_longest(
            [f'{self._dataset_root_dirs[root_index]}{zarr_array.name}']
            * self._factor ** 2,
            self._slice_indexes,
        )
