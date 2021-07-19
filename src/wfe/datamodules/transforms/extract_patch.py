import numpy as np


class ExtractRandomPatch:
    """Extract a random patch of a given zarr array."""

    def __init__(self, patch_size):
        self._patch_size = patch_size

    def __call__(self, sample: dict) -> dict:

        patch = sample['patch']
        ps = self._patch_size
        grid_size = patch.shape[-1] // ps
        y, x = np.random.randint(grid_size, size=2)

        sample['patch'] = patch[
            :,
            :,
            y * ps: (y + 1) * ps,
            x * ps: (x + 1) * ps,
        ]

        return sample
