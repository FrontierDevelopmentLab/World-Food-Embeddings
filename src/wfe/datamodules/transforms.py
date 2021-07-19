import numpy as np
import torch
from numpy.random import RandomState
from torchvision.transforms import Normalize


def item_to_int16(item):
    return {
        'patch': item['patch'].astype(np.int16),
        'mask': item['mask'],
        'timestamps': item['timestamps'],
    }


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

        return item


# TODO: looks at mask instead of sum
# TODO: case for zarr
class ItemRemoveZeroRevisits:
    """Removes zero revistis from a numpy array."""

    def __call__(self, item: dict) -> dict:
        patch = item['patch']  # (T, C, H, W)
        ix_remove = patch.sum(axis=(1, 2, 3)) == 0
        item['patch'] = patch[~ix_remove]
        item['mask'] = item['mask'][~ix_remove]
        item['timestamps'] = item['timestamps'][~ix_remove]

        return item


class ItemRandomRevisits:
    """Extract k random revisits of a zarr array."""

    def __init__(self, size: int, seed: int = 1337):
        self._random_state = RandomState(seed)
        self._size = size

    def __call__(self, item: dict) -> dict:
        patch = item['patch']
        T = patch.shape[0]
        ix_time = self._random_state.choice(range(T), size=self._size, replace=False)
        # Assuming patch is zarr
        item['patch'] = patch.oindex[ix_time]
        item['mask'] = item['mask'][ix_time]
        item['timestamps'] = item['timestamps'][ix_time]
        return item


class ItemNumpyToTensor:
    """Converts numpy arrays in the item to tensors."""

    def __init__(self, dtype):
        self.dtype = dtype

    def __call__(self, item: dict) -> dict:
        item['patch'] = torch.as_tensor(item['patch'], dtype=self.dtype)
        item['mask'] = torch.as_tensor(item['mask'], dtype=self.dtype)
        return item


class ItemNormalize:
    def __init__(self, mean, std):
        self.normalize = Normalize(mean=mean, std=std)

    def __call__(self, item: dict) -> dict:
        item['patch'] = self.normalize(item['patch'])
        return item
