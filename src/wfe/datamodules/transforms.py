from typing import List
from typing import Optional

import kornia.augmentation as K
import numpy as np
import torch
from numpy.random import RandomState
from PIL import Image
from pl_bolts.models.self_supervised.moco.transforms import GaussianBlur
from pl_bolts.models.self_supervised.moco.transforms import imagenet_normalization
from skimage.exposure import rescale_intensity
from skimage.transform import resize
from torchvision import transforms
from torchvision.transforms import Normalize

#
#


def item_to_int16(item):
    r = {
        'chip': item['chip'].compute().astype(np.int16),
        'perc': item['perc'],
        'mask': item['mask'],
        'timestamps': item['timestamps'],
    }

    if 'label' in item.keys():
        r['label'] = item['label'].astype(np.int16),

    return r


class ComputeDaskToNumpy:
    def __init__(self, dtype: np.dtype):
        self._dtype = dtype

    def __call__(self, item: dict):
        item['chip'] = item['chip'].compute().astype(self._dtype)
        item['mask'] = item['mask'].compute().astype(self._dtype)

        return item


class ItemRandomChip:
    """Extract a random chip of a zarr array."""

    def __init__(self, chip_size, seed: int = 1337):
        self._random_state = RandomState(seed)
        self._chip_size = chip_size

    def __call__(self, item: dict) -> dict:
        chip = item['chip']
        ps = self._chip_size
        grid_size = chip.shape[-1] // ps
        y, x = self._random_state.randint(grid_size, size=2)
        y = 0
        x = 0

        # Works for both numpy as zarr.
        item['chip'] = chip[
            :,
            :,
            y * ps: (y + 1) * ps,
            x * ps: (x + 1) * ps,
        ]

        if 'label' in item.keys():
            item['label'] = item['label'][y * ps: (y + 1) * ps, x * ps: (x + 1) * ps]

        return item


# TODO: using zarr mask is not working, mask has all 1s but patch is black
class ItemRemoveZeroRevisits:
    """Removes zero revistis from a numpy array."""

    def __init__(self, channels: Optional[List[int]] = None):
        self._channels = channels

    def __call__(self, item: dict) -> dict:
        chip = item['chip']  # (T, C, H, W)
        if not self._channels:
            self._channels = list(range(chip.shape[1]))
        ix_nonzero = item['chip'][:, self._channels, :, :].any(axis=(2, 3)).all(axis=1)
        item['chip'] = chip[ix_nonzero]
        item['mask'] = item['mask'][ix_nonzero]
        item['timestamps'] = item['timestamps'][ix_nonzero]
        item['perc'] = item['perc'][ix_nonzero]

        return item


class ItemRemoveEmptyRevisits:
    """Removes zero revistis from a numpy array."""

    def __init__(self, channels: Optional[List[int]] = None):
        self._channels = channels

    def __call__(self, item: dict) -> dict:
        chip = item['chip']  # (T, C, H, W)
        if not self._channels:
            self._channels = list(range(chip.shape[1]))

        ix_nonzero = item['perc'].any(axis=-1).all(axis=1)
        item['chip'] = chip[ix_nonzero]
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
        chip = item['chip']
        T = chip.shape[0]
        ix_time = self._random_state.choice(range(T), size=self._size, replace=False)
        # Assuming patch is zarr
        item['chip'] = chip[ix_time]
        item['mask'] = item['mask'][ix_time]
        item['timestamps'] = item['timestamps'][ix_time]
        item['perc'] = item['perc'][ix_time]
        return item


class SouthEnglandLabelsCropNoCrop:
    def __call__(self, item: dict) -> dict:
        item['label'] = (item['label'] < 70) * 1  # as int [0,1]
        return item


class SouthEnglandLabelsDigimapCropNoCrop:
    def __call__(self, item: dict) -> dict:
        item['label'] = (item['label'] == 4) * 1  # as int [0,1]
        return item


class ItemBands:
    """Extract k bands."""

    def __init__(self, bands):
        self._bands = bands  # example [3,2,1]

    def __call__(self, item: dict) -> dict:
        chip = item['chip']
        mask = item['mask']
        perc = item['perc']
        # Assuming patch is zarr
        item['chip'] = chip[:, self._bands]
        item['mask'] = mask[:, self._bands]
        item['perc'] = perc[:, self._bands]
        return item


class ItemSelectTimeStep:
    """Extract a single timestemp"""

    def __init__(self, timestep_nb):
        self._timestep_nb = timestep_nb

    def __call__(self, item: dict) -> dict:
        item['chip'] = item['chip'][self._timestep_nb]
        item['mask'] = item['mask'][self._timestep_nb]
        item['perc'] = item['perc'][self._timestep_nb]
        return item


class ItemResize:
    """resize chip and label"""

    def __init__(self, target_size):
        self._target_size = target_size

    def __call__(self, item: dict) -> dict:

        item['chip'] = np.r_[
            [
                resize(i, self._target_size, preserve_range=True)
                for i in item['chip'].transpose(0, 2, 3, 1)
            ]
        ]
        item['chip'] = item['chip'].transpose(0, 3, 1, 2)

        item['label'] = resize(item['label'], self._target_size, preserve_range=True)

        return item


class ItemReshapeLabel:
    """reshape label to have same dim as input"""

    def __call__(self, item: dict) -> dict:
        item['label'] = item['label'].reshape(1, *item['label'].shape)
        return item


class ItemToTensor:
    """Converts numpy arrays in the item to tensors all with the same type."""

    def __init__(self, dtype):
        self.dtype = dtype

    def __call__(self, item: dict) -> dict:
        item['chip'] = torch.as_tensor(item['chip'], dtype=self.dtype)
        item['mask'] = torch.as_tensor(item['mask'], dtype=self.dtype)
        if 'label' in item.keys():
            item['label'] = torch.as_tensor(item['label'], dtype=self.dtype)
        return item


class ItemDropKey:
    """Drops a key from an item"""

    def __init__(self, key):
        self.key = key

    def __call__(self, item: dict) -> dict:
        return {k: v for k, v in item.items() if k != self.key}


class ItemNumpyToTensor:
    """Converts numpy arrays in the item to tensors."""

    def __call__(self, item: dict) -> dict:

        item['chip'] = torch.as_tensor(item['chip'], dtype=torch.float32)
        item['mask'] = torch.as_tensor(item['mask'], dtype=torch.int16)
        item['perc'] = torch.as_tensor(item['perc'], dtype=torch.float32)
        if 'label' in item.keys():
            item['label'] = torch.as_tensor(item['label'], dtype=torch.float32)
        return item


class ItemNormalize:
    def __init__(self, mean, std):
        self.normalize = Normalize(mean=mean, std=std)

    def __call__(self, item: dict) -> dict:
        item['chip'] = self.normalize(item['chip'])
        return item


class ItemTopNRevisits:
    """Extract top N less saturated revisits of a dask array considering the channel bands."""

    def __init__(self, topn, channels: Optional[List[int]] = None):
        self._channels = channels
        self._topn = topn

    def __call__(self, item: dict) -> dict:
        chip = item['chip']  # (T, C, H, W)
        if not self._channels:
            self._channels = list(range(chip.shape[1]))
        pband = item['perc'][:, self._channels, :]
        pband_avg = np.mean(pband, axis=(1, 2))
        pband_avgsorted_idx = pband_avg.argsort()
        pband_gt0_sorted_idx = pband_avgsorted_idx[pband_avg[pband_avgsorted_idx] > 0]
        pband_gt0_sorted_idx_topn = pband_gt0_sorted_idx[: self._topn]
        item['chip'] = chip[pband_gt0_sorted_idx_topn]
        item['mask'] = item['mask'][pband_gt0_sorted_idx_topn]
        item['timestamps'] = item['timestamps'][pband_gt0_sorted_idx_topn]
        item['perc'] = item['perc'][pband_gt0_sorted_idx_topn]

        return item


class ItemTopNRevisitsNoZeros:
    """Extract top N less saturated revisits of a dask array considering the channel bands."""

    def __init__(self, topn, channels: Optional[List[int]] = None):
        self._channels = channels
        self._topn = topn

    def __call__(self, item: dict) -> dict:
        chip = item['chip']  # (T, C, H, W)
        if not self._channels:
            self._channels = list(range(chip.shape[1]))
        pband = item['perc'][:, self._channels, :]
        pband_avg = np.mean(pband, axis=(1, 2))
        pband_avgsorted_idx = pband_avg.argsort()
        pband_gt0_sorted_idx = pband_avgsorted_idx[pband_avg[pband_avgsorted_idx] > 0]
        # pband_gt0_sorted_idx_topn = pband_gt0_sorted_idx[: self._topn] TODO: assigned but not used

        topn_band0 = chip[pband_gt0_sorted_idx, 0, :, :]
        percentage_zeros = np.array(
            [
                np.sum(topn_band0[i, :, :] == 0) / (1000 * 1000)
                for i in range(topn_band0.shape[0])
            ],
        )
        images_not_cut = percentage_zeros < 0.05
        pband_gt0_sorted_idx_topn_nozeros = pband_gt0_sorted_idx[images_not_cut]

        item['chip'] = chip[pband_gt0_sorted_idx_topn_nozeros][: self._topn]
        item['mask'] = item['mask'][pband_gt0_sorted_idx_topn_nozeros][: self._topn]
        item['timestamps'] = item['timestamps'][pband_gt0_sorted_idx_topn_nozeros][
            : self._topn
        ]
        item['perc'] = item['perc'][pband_gt0_sorted_idx_topn_nozeros][: self._topn]
        return item


class ItemBestRevisitsPerMonth:
    """Get the best images per month for a dask array considering the channel bands."""

    def __init__(self, channels: Optional[List[int]] = None):
        self._channels = channels

    def __call__(self, item: dict) -> dict:
        timestamps = item['timestamps']
        best_images_per_month = []
        for i in range(1, 6):   # get the best images for each month
            chip = item['chip']
            time_stamps_jan = obtain_time_stamps_in_month(timestamps, i)
            pband = item['perc'][time_stamps_jan][:, self._channels]
            pband_avg = np.mean(pband, axis=(1, 2))
            pband_avgsorted_idx = pband_avg.argsort()
            pband_gt0_sorted_idx = pband_avgsorted_idx[pband_avg[pband_avgsorted_idx] > 0]
            topn_band0 = chip[pband_gt0_sorted_idx, 0, :, :]
            percentage_zeros = np.array(
                [
                    np.sum(topn_band0[i, :, :] == 0) / (1000 * 1000)
                    for i in range(topn_band0.shape[0])
                ],
            )
            images_not_cut = percentage_zeros < 0.05
            pband_gt0_sorted_idx_topn_nozeros = pband_gt0_sorted_idx[images_not_cut]
            indexes_ts_jan = np.where(time_stamps_jan)[0]
            best_image_month = indexes_ts_jan[pband_gt0_sorted_idx_topn_nozeros][0]
            best_images_per_month.append(best_image_month)

        item['chip'] = item['chip'][best_images_per_month]
        item['mask'] = item['mask'][best_images_per_month]
        item['timestamps'] = item['timestamps'][best_images_per_month]
        item['perc'] = item['perc'][best_images_per_month]
        return item


class ItemSecoPrepared:
    """Prepare items for SeCo intake."""

    def __init__(self, mean, std):
        self.normalize = Normalize(mean=mean, std=std)
        self.color_jitter = K.ColorJitter(0.4, 0.4, 0.4, 0.1)
        self.grey_scale = K.RandomGrayscale(p=0.2)
        self.random_flip = K.RandomHorizontalFlip(p=0.3)

    def __call__(self, item):
        chip = item['chip']

        # Assuming patch is zarr
        t0 = chip[0]
        t1 = chip[1]
        t2 = chip[2]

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
    t_norm = t / t.max()
    t_norm_cj = cj(t_norm)
    t_norm_gs_cj = gs(t_norm_cj)
    t_norm_rf_gs_cj = rf(t_norm_gs_cj)
    t_aug = t_norm_rf_gs_cj * t.max()
    return t_aug[0]


class Item0to255NormalizeAndPrepareForSegmentation:

    def __call__(self, item):
        img = item['chip'] / 10000
        img = rescale_intensity(img)
        img = np.clip(img * 255.0, 0, 255).astype(np.float32)
        item['chip'] = img
        item['chip'] = item['chip'].reshape(1, *item['chip'].shape)[:, 0, :, :]
        item['label'] = item['label'].astype(np.int32)
        item['label'] = item['label'].reshape(1, *item['label'].shape)
        return item


class ItemToCuda:

    def __call__(self, item):
        item['chip'] = torch.Tensor(item['chip']).cuda()
        item['label'] = torch.Tensor(item['label']).cuda()
        return item


class ItemImageNetNormalizeAndPrepareForSegmentation:

    def __init__(self):
        self.imagenet_normalization = imagenet_normalization()
        self.preprocess = transforms.Compose(
            [
                transforms.ToTensor(),
                imagenet_normalization(),
            ],
        )

    def __call__(self, item):

        img = item['chip'] / 10000
        img = rescale_intensity(img)
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        img = img.squeeze().transpose(1, 2, 0)
        img_pil = Image.fromarray(img)
        item['chip'] = self.preprocess(img_pil)
        item['chip'] = item['chip'].reshape(1, *item['chip'].shape)
        item['label'] = item['label'].astype(np.float32)
        item['label'] = item['label'].reshape(1, *item['label'].shape)
        return item


class ItemSecoPrepared_norm:
    augment = transforms.Compose(
        [
            transforms.RandomApply(
                [
                    transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),  # not strengthened
                ],
                p=0.8,
            ),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply([GaussianBlur([0.1, 2.0])], p=0.5),
            transforms.RandomHorizontalFlip(),
        ],
    )
    preprocess = transforms.Compose(
        [
            # transforms.RandomResizedCrop(224, scale=(0.2, 1.)),
            transforms.ToTensor(),
            imagenet_normalization(),
        ],
    )

    def __call__(self, item):
        chip = item['chip']
        # Assuming patch is zarr
        t0 = chip[0]
        t1 = chip[1]
        t2 = chip[2]

        t0_im = normalize_to_255(t0)
        t1_im = normalize_to_255(t1)
        t2_im = normalize_to_255(t2)

        q = t0_im
        k0 = self.augment(t1_im)
        k1 = t2_im
        k2 = self.augment(t0_im)

        q = self.preprocess(q)
        k0 = self.preprocess(k0)
        k1 = self.preprocess(k1)
        k2 = self.preprocess(k2)

        return q, [k0, k1, k2]


class TimeSeriesTransform1:

    def __call__(self, item):
        chip = item['chip']

        q = chip.permute(1, 0, 2, 3)

        k = q

        return q, k


def normalize_to_255(chip):

    img = chip / 10000
    img = rescale_intensity(img)
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    img = img.transpose(1, 2, 0)
    img_pil = Image.fromarray(img)
    return img_pil


def obtain_time_stamps_in_month(timestamps, i):
    start_date = '2021-0' + str(i) + '-01'
    end_date = '2021-0' + str(i+1) + '-01'
    month_i_index_s = start_date < timestamps
    month_i_index_e = timestamps < end_date
    month_i_index = month_i_index_s * month_i_index_e
    month_i_timestamps = month_i_index
    return month_i_timestamps
