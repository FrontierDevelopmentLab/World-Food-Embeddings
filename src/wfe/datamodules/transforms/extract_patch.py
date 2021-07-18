import numpy as np


class ExtractRandomPatch:
    """Extract a random patch of a given zarr array."""

    def __init__(self, patch_size):
        self._patch_size = patch_size

    def __call__(self, sample):

        patch = sample['patch']
        random_point = np.random.randint(
            patch.shape[-1] // self._patch_size, size=(1, 2),
        ).squeeze()

        sample['patch'] = patch[
            :,
            :,
            random_point[0]: random_point[0] + self._patch_size,
            random_point[1]: random_point[1] + self._patch_size,
        ]

        return sample
