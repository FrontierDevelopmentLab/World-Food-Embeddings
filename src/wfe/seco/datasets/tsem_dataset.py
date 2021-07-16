# import os
# from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import zarr
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

RGB_BANDS = ['B4', 'B3', 'B2']


class TimeSeriesEmbeddingsBase(Dataset):
    def __init__(self, root, bands=None, transform=None):
        super().__init__()
        self.root = root
        self.bands = bands if bands is not None else RGB_BANDS
        self.transform = transform

        self._patches = None
        self._samples = None
        self._group = None
        self._masks = None
        self._timestamps = None

    @property
    def group(self):
        if self._group is None:
            self._group = self.get_group()
        return self._group

    @property
    def timestamps(self):
        if self._timestamps is None:
            self._timestamps = self.get_timestamps()
        return self._timestamps

    @property
    def patches(self):
        if self._patches is None:
            self._patches = self.get_patches()
        return self._patches

    @property
    def masks(self):
        if self._masks is None:
            self._masks = self.get_masks()
        return self._masks

    @property
    def samples(self):
        if self._samples is None:
            self._samples = self.get_samples()
        return self._samples

    def get_samples(self):
        raise NotImplementedError

    def get_patches(self):
        raise NotImplementedError

    def get_masks(self):
        raise NotImplementedError

    def __len__(self):
        return len(self.samples)


def get_patch_from_data(
    patch,
    dates_index_use,
    date_idx,
    top_corner_x,
    top_corner_y,
    size_crop,
):
    chip = patch.get_orthogonal_selection(
        (
            dates_index_use[date_idx],
            [3, 2, 1],
            slice(
                top_corner_x,
                top_corner_x + size_crop,
            ),
            slice(top_corner_y, top_corner_y + size_crop),
        ),
    ).transpose(1, 2, 0)
    chip[chip > 2000] = 2000
    return chip


def normalize_to_255(chip):
    img = chip / np.max(chip)
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    img_pil = Image.fromarray(img)
    return img_pil


class TimeSeriesEmbeddingsMultiAug(TimeSeriesEmbeddingsBase):
    # augment = transforms.Compose(
    #     [
    #         transforms.RandomApply(
    #             [
    #                 transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),  # not strengthened
    #             ],
    #             p=0.8,
    #         ),
    #         transforms.RandomGrayscale(p=0.2),
    #         transforms.RandomApply([GaussianBlur([0.1, 2.0])], p=0.5),
    #         transforms.RandomHorizontalFlip(),
    #     ],
    # )
    preprocess = transforms.Compose(
        [

            torch.as_tensor,
            transforms.Normalize(0, 1),
            # transforms.RandomResizedCrop(224, scale=(0.2, 1.)),
            # transforms.ToTensor(),
            # imagenet_normalization(),
        ],
    )

    def get_group(self):
        # group = zarr.open_consolidated(GCSMap(self.root))
        group = zarr.open_consolidated(self.root)
        return group

    def get_timestamps(self):
        patch_timestamps = []
        for group_key in list(self.group.group_keys()):
            time_array = list(self.group[group_key]['timestamps'][:])
            time_array = list(map(lambda x: datetime.strptime(x, '%Y-%m-%d %H:%M:%S.%f'), time_array))
            number_of_patches = len(list(self.group[group_key])) - 1

            patch_timestamps.extend([time_array] * number_of_patches)
        return patch_timestamps

    def get_patches(self):
        patches = []
        for group_key in list(self.group.group_keys()):
            for array in list(self.group[group_key]):
                # ignore timestamps
                if array != 'timestamps':
                    # append the array
                    patches.append(self.group[group_key][array].data)
        return patches

    def get_masks(self):
        masks = []
        for group_key in list(self.group.group_keys()):
            for array in list(self.group[group_key]):
                # ignore timestamps
                if array != 'timestamps':
                    # append the array
                    masks.append(self.group[group_key][array].mask)
        return masks

    def get_samples(self):
        samples = np.arange(0, len(self.patches))
        return samples

    def __getitem__(self, index):
        idx = self.samples[index]

        patch = self.patches[idx][:].astype(np.float32)
        mask = self.masks[idx][:]
        timestamps = self.timestamps[idx]

        # get 3 dates that are available for
        # dates_index_use = np.where(
        #     np.sum(
        #         mask.get_orthogonal_selection((slice(None), slice(1, 4))) == 1, axis=1,
        #     ) == 3,
        # )[0]

        # size_crop = 224
        # top_corner_x = np.random.randint(0, 1000 - size_crop)
        # top_corner_y = np.random.randint(0, 1000 - size_crop)

        # # read only random cropped patch

        # t0 = get_patch_from_data(
        #     patch,
        #     dates_index_use,
        #     0,
        #     top_corner_x,
        #     top_corner_y,
        #     size_crop,
        # )
        # t0_im = normalize_to_255(t0)

        # t1 = get_patch_from_data(
        #     patch,
        #     dates_index_use,
        #     1,
        #     top_corner_x,
        #     top_corner_y,
        #     size_crop,
        # )
        # t1_im = normalize_to_255(t1)

        # t2 = get_patch_from_data(
        #     patch,
        #     dates_index_use,
        #     2,
        #     top_corner_x,
        #     top_corner_y,
        #     size_crop,
        # )
        # t2_im = normalize_to_255(t2)

        # q = t0_im
        # k0 = self.augment(t1_im)
        # k1 = t2_im
        # k2 = self.augment(t0_im)

        # q = self.preprocess(q)
        # k0 = self.preprocess(k0)
        # k1 = self.preprocess(k1)
        # k2 = self.preprocess(k2)

        return {'patch': self.preprocess(patch), 'mask': torch.as_tensor(mask), 'timestamps': timestamps}
