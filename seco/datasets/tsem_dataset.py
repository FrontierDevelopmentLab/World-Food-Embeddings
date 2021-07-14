# import os
# from pathlib import Path
import numpy as np
import zarr
from gcsfs import GCSMap
from torch.utils.data import Dataset
# import rasterio
# import xarray as xr
# from PIL import Image
# from pl_bolts.models.self_supervised.moco.transforms import GaussianBlur
# from pl_bolts.models.self_supervised.moco.transforms import imagenet_normalization
# from torchvision import transforms


ALL_BANDS = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12']
RGB_BANDS = ['B4', 'B3', 'B2']

QUANTILES = {
    'min_q': {
        'B2': 3.0,
        'B3': 2.0,
        'B4': 0.0,
    },
    'max_q': {
        'B2': 88.0,
        'B3': 103.0,
        'B4': 129.0,
    },
}


class TimeSeriesEmbeddingsBase(Dataset):

    def __init__(self, root, bands=None, transform=None):
        super().__init__()
        self.root = root
        self.bands = bands if bands is not None else RGB_BANDS
        self.transform = transform

        self._patches = None
        self._samples = None
        self._group = None

    @property
    def group(self):
        if self._group is None:
            self._group = self.get_group()
        return self._group

    @property
    def patches(self):
        if self._patches is None:
            self._patches = self.get_patches()
        return self._patches

    @property
    def samples(self):
        if self._samples is None:
            self._samples = self.get_samples()
        return self._samples

    def get_samples(self):
        raise NotImplementedError

    def get_patches(self):
        raise NotImplementedError

    def __len__(self):
        return len(self.samples)


class TimeSeriesEmbeddingsMultiAug(TimeSeriesEmbeddingsBase):

    def get_group(self):
        group = zarr.open_consolidated(GCSMap(self.root))
        return group

    def get_patches(self):
        patches = []
        for group_key in list(self.group.group_keys()):
            for array in self.group[group_key].arrays():
                # ignore timestamps
                if array[0] != 'timestamps':
                    patches.append(array[1])  # append the array
        return patches

    def get_samples(self):
        samples = np.arange(0, len(self.patches))
        return samples

    def __getitem__(self, index):
        idx = self.samples[index]

        q = self.patches[idx].shape
        return q
