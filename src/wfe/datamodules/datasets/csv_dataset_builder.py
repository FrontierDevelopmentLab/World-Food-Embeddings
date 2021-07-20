import itertools
from itertools import zip_longest
from typing import Iterable
from typing import List
from typing import Optional

import pandas as pd
from wfe.datamodules.datasets.utils import get_zarr_arrays_by_name
from wfe.datamodules.datasets.utils import open_zarr_group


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
