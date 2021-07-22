from typing import List
from typing import Optional

import kornia.augmentation as K
import numpy as np
import torch
from numpy.random import RandomState
from torchvision.transforms import Normalize


def item_to_int16(item):
    r = {
        'patch': item['patch'].astype(np.int16).compute(),
        'perc': item['perc'],
        'mask': item['mask'],
        'timestamps': item['timestamps'],
    }

    if 'label' in item.keys():
        r['label'] = item['label'].astype(np.int16).compute(),

    return r


class ItemRandomChip:
    """Extract a random patch of a zarr array."""

    def __init__(self, patch_size, seed: int = 1337):
        self._random_state = RandomState(seed)
        self._patch_size = patch_size

    def __call__(self, item: dict) -> dict:
        patch = item['patch']
        ps = self._patch_size
        grid_size = patch.shape[-1] // ps
        y, x = self._random_state.randint(grid_size, size=2)

        # Works for both numpy as zarr.
        item['patch'] = patch[
            :,
            :,
            y * ps: (y + 1) * ps,
            x * ps: (x + 1) * ps,
        ]

        if 'label' in item.keys():
            item['label'] = item['label'][
                y * ps: (y + 1) * ps,
                x * ps: (x + 1) * ps
            ]

        return item


# TODO: using zarr mask is not working, mask has all 1s but patch is black
class ItemRemoveZeroRevisits:
    """Removes zero revistis from a numpy array."""

    def __init__(self, channels: Optional[List[int]] = None):
        self._channels = channels

    def __call__(self, item: dict) -> dict:
        patch = item['patch']  # (T, C, H, W)
        if not self._channels:
            self._channels = list(range(patch.shape[1]))
        ix_nonzero = item['patch'][:, self._channels, :, :].any(axis=(2, 3)).all(axis=1)
        item['patch'] = patch[ix_nonzero]
        item['mask'] = item['mask'][ix_nonzero]
        item['timestamps'] = item['timestamps'][ix_nonzero]
        item['perc'] = item['perc'][ix_nonzero]

        return item


class ItemRemoveEmptyRevisits:
    """Removes zero revistis from a numpy array."""

    def __init__(self, channels: Optional[List[int]] = None):
        self._channels = channels

    def __call__(self, item: dict) -> dict:
        patch = item['patch']  # (T, C, H, W)
        if not self._channels:
            self._channels = list(range(patch.shape[1]))

        ix_nonzero = item['perc'].any(axis=-1).all(axis=1)
        item['patch'] = patch[ix_nonzero]
        item['mask'] = item['mask'][ix_nonzero]
        item['timestamps'] = item['timestamps'][ix_nonzero]
        item['perc'] = item['perc'][ix_nonzero]

        return item


class ItemRandomRevisits:
    """Extract k random revisits of a dask array."""

    def __init__(self, size: int, seed: int = 1337):
        self._random_state = RandomState(seed)
        self._size = size

    def __call__(self, item: dict) -> dict:
        patch = item['patch']
        T = patch.shape[0]
        ix_time = self._random_state.choice(range(T), size=self._size, replace=False)
        # Assuming patch is zarr
        item['patch'] = patch[ix_time]
        item['mask'] = item['mask'][ix_time]
        item['timestamps'] = item['timestamps'][ix_time]
        item['perc'] = item['perc'][ix_time]
        return item


class SouthEnglandLabelsCropNoCrop:

    def __call__(self, item: dict) -> dict:
        item['label'] = (item['label'] < 70)*1  # as int [0,1]
        return item


class ItemBands:
    """Extract k bands of a dask array."""

    def __init__(self, bands):
        self._bands = bands  # example [3,2,1]

    def __call__(self, item: dict) -> dict:
        patch = item['patch']
        perc = item['perc']
        # Assuming patch is zarr
        item['patch'] = patch[:, self._bands]
        item['perc'] = perc[:, self._bands]
        return item


class ItemToTensor:
    """Converts numpy arrays in the item to tensors."""

    def __init__(self, dtype):
        self.dtype = dtype

    def __call__(self, item: dict) -> dict:
        item['patch'] = torch.as_tensor(item['patch'], dtype=self.dtype)
        item['mask'] = torch.as_tensor(item['mask'], dtype=self.dtype)
        if 'label' in item.keys():
            item['label'] = torch.as_tensor(item['label'], dtype=self.dtype)
        return item


class ItemNormalize:
    def __init__(self, mean, std):
        self.normalize = Normalize(mean=mean, std=std)

    def __call__(self, item: dict) -> dict:
        item['patch'] = self.normalize(item['patch'])
        return item


class ItemTopNRevisits:
    """Extract top N less saturated revisits of a dask array considering the channel bands."""

    def __init__(self, topn, channels: Optional[List[int]] = None):
        self._channels = channels
        self._topn = topn

    def __call__(self, item: dict) -> dict:
        patch = item['patch']  # (T, C, H, W)
        if not self._channels:
            self._channels = list(range(patch.shape[1]))
        pband = item['perc'][:, self._channels, :]
        pband_avg = np.mean(pband, axis=(1, 2))
        pband_avgsorted_idx = pband_avg.argsort()
        pband_gt0_sorted_idx = pband_avgsorted_idx[pband_avg[pband_avgsorted_idx] > 0]
        pband_gt0_sorted_idx_topn = pband_gt0_sorted_idx[:self._topn]
        item['patch'] = patch[pband_gt0_sorted_idx_topn]
        item['mask'] = item['mask'][pband_gt0_sorted_idx_topn]
        item['timestamps'] = item['timestamps'][pband_gt0_sorted_idx_topn]
        item['perc'] = item['perc'][pband_gt0_sorted_idx_topn]

        return item


class ItemSecoPrepared:
    """Extract k bands of a dask array."""

    def __init__(self, mean, std):
        self.normalize = Normalize(mean=mean, std=std)
        self.color_jitter = K.ColorJitter(0.4, 0.4, 0.4, 0.1)
        self.grey_scale = K.RandomGrayscale(p=0.2)
        self.random_flip = K.RandomHorizontalFlip(p=0.3)

    def __call__(self, item):
        patch = item['patch']
        # Assuming patch is zarr
        t0 = patch[0]
        t1 = patch[1]
        t2 = patch[2]

        q = t0
        k0 = augment(t1, self.color_jitter, self.grey_scale, self.random_flip)
        k1 = t2
        k2 = augment(t2, self.color_jitter, self.grey_scale, self.random_flip)

        q = self.normalize(q)
        k0 = self.normalize(k0)
        k1 = self.normalize(k1)
        k2 = self.normalize(k2)
        return q, [k0, k1, k2]


def augment(t, cj, gs, rf):
    # need to add some augmentations for seco: the ones for seco are
    # transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),  # not strengthened
    # transforms.RandomGrayscale(p=0.2),
    # transforms.RandomApply([GaussianBlur([.1, 2.])], p=0.5),
    # transforms.RandomHorizontalFlip(),
    t_norm = t/t.max()
    t_norm_cj = cj(t_norm)
    t_norm_gs_cj = gs(t_norm_cj)
    t_norm_rf_gs_cj = rf(t_norm_gs_cj)
    t_aug = t_norm_rf_gs_cj*t.max()
    return t_aug[0]
