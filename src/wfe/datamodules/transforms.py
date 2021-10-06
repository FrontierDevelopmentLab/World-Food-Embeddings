import random
from datetime import datetime
from itertools import product
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import numpy as np
import torch
from numpy.random import RandomState
from PIL import Image
from skimage.exposure import rescale_intensity
from skimage.filters import gaussian
from torchvision import transforms
from torchvision.transforms import Normalize


class NormalizeNumpy:
    """normalizes a numpy array like torchvision.transforms.Normalize"""

    def __init__(self, mean, std):
        mean = np.r_[mean] if type(mean) == list else mean
        std = np.r_[std] if type(std) == list else std
        if len(mean.shape) == 1:
            mean = mean.reshape(-1, 1, 1)
        if len(std.shape) == 1:
            std = std.reshape(-1, 1, 1)

        self.mean = mean
        self.std = std

    def __call__(self, img):
        return (img - self.mean) / self.std


class ItemSouthEnglandRegroup:
    """regroup South England labels with larger aggregate groups"""

    def __init__(self, groups: Dict):
        self._groups = groups

    def __call__(self, item: dict):
        new_labels = np.zeros(item["label"].shape, dtype=np.uint8)

        for kk, vv in self._groups.items():
            new_labels[np.isin(item["label"], np.array(vv))] = kk

        item["label"] = new_labels

        return item


class ItemRandomChip:
    """Extract a random chip of a zarr array."""

    def __init__(self, chip_size, seed: int = 1337):
        self._random_state = RandomState(seed)
        self._chip_size = chip_size

    def __call__(self, item: dict) -> dict:
        chip = item["chip"]
        ps = self._chip_size
        grid_size = chip.shape[-1] // ps
        y, x = self._random_state.randint(grid_size, size=2)
        # Works for both numpy as zarr.
        item["chip"] = chip[
            ..., y * ps : (y + 1) * ps, x * ps : (x + 1) * ps,
        ]

        if "label" in item.keys():
            item["label"] = item["label"][
                ..., y * ps : (y + 1) * ps, x * ps : (x + 1) * ps
            ]

        return item


class ItemRandomNeighbour:
    """Extract a random chip of a zarr array."""

    def __init__(self, cached_chip_size=1000):
        self._cached_chip_size = cached_chip_size

    def __call__(self, item: dict) -> dict:
        chip = item["chip"]
        ps = chip.shape[-1]
        patch_coords = item["path"].split("/")[-2]
        patch_coords = eval(patch_coords)

        possible_i = [patch_coords[0] - ps, patch_coords[0] + ps]
        possible_j = [patch_coords[1] - ps, patch_coords[1] + ps]
        possible_positions = list(product(possible_i, possible_j))

        possible_positions = list(
            filter(
                lambda x: x[0] >= 0
                and x[0] <= self._cached_chip_size - ps
                and x[1] >= 0
                and x[1] <= self._cached_chip_size - ps,
                possible_positions,
            ),
        )

        item["q"] = chip
        item["k"] = []
        k_i, k_j = random.choice(possible_positions)
        path = "/".join(item["path"].split("/")[:-2])
        item["k"].append(np.load(f"{path}/{(k_i,k_j)}/chip.npz")["arr_0"])

        return item


class ItemSqueeze:
    """Squeeze dimsions of item keys"""

    def __init__(self, keyslist: List[str]):
        self._keyslist = keyslist

    def __call__(self, item: dict) -> dict:
        for kk in self._keyslist:
            item[kk] = torch.squeeze(item[kk])

        return item


class ItemRandomRevisits:
    """Extract k random revisits of a dask array."""

    def __init__(self, size: int, seed: int = 1337):
        self._random_state = RandomState(seed)
        self._size = size

    def __call__(self, item: dict) -> dict:
        chip = item["chip"]
        T = chip.shape[0]
        ix_time = self._random_state.choice(range(T), size=self._size, replace=False)
        # Assuming patch is zarr
        item["chip"] = chip[ix_time]
        item["mask"] = item["mask"][ix_time]
        item["timestamps"] = item["timestamps"][ix_time]
        item["perc"] = item["perc"][ix_time]
        return item


class SouthEnglandLabelsDigimapCropNoCrop:
    def __call__(self, item: dict) -> dict:
        item["label"] = (
            (item["label"] == 4) | (item["label"] == 3)
        ) * 1  # as int [0,1]
        return item


class LabelsPctCrop:
    def __call__(self, item: dict, pos_class: int = 1) -> dict:
        item["label"] = (item["label"] == pos_class).mean()
        return item


class CreateLRandHR:
    def __init__(self, size=32, scale=3):
        self._size = size
        self._scale = scale

    def __call__(self, item: dict):
        chip = item["chip"]
        lr = torch.nn.functional.interpolate(
            chip, size=self._size, mode="bicubic", align_corners=True,
        )

        hr = torch.median(chip, axis=0)[0]
        hr = hr[..., : self._size * self._scale, : self._size * self._scale]
        item["lr"] = lr
        item["hr"] = hr
        return item


import albumentations as A


class ChipAsTarget:
    def __call__(self, item: dict):
        item["labels"] = item["chip"].copy()  # np.median(item["chip"], axis=0)
        return item


class Cutout:
    def __init__(self):

        self.transform = A.CoarseDropout(
            max_holes=2,
            max_height=8,
            max_width=8,
            min_holes=1,
            min_height=4,
            min_width=4,
            fill_value=0,
            mask_fill_value=None,
            always_apply=False,
            p=1.0,
        )

    def __call__(self, item: dict):
        seed = random.randint(0, 99999)
        aug_revisits = []
        for x in item["chip"]:
            random.seed(seed)
            transformed = self.transform(
                image=x.transpose(1, 2, 0), masks=[item["labels"], item["field_ids"]],
            )
            aug_revisits.append(transformed["image"].transpose(2, 0, 1))
        item["chip"] = torch.from_numpy(np.stack(aug_revisits))
        item["labels"] = transformed["masks"][0]
        item["field_ids"] = transformed["masks"][1]

        return item


class KAug:
    def __init__(self):

        self.transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(p=0.5),
            ],
            p=1,
        )

    def __call__(self, item: dict):
        seed = random.randint(0, 99999)
        aug_revisits = []
        for x in item["labels"]:
            random.seed(seed)
            transformed = self.transform(image=x.transpose(1, 2, 0),)
            aug_revisits.append(transformed["image"].transpose(2, 0, 1))
        item["labels"] = np.stack(aug_revisits)
        return item


class ImageAug:
    def __init__(self, shuffle_time=True):
        self.shuffle_time = shuffle_time
        self.transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(p=0.5),
            ],
            p=1,
        )

    def __call__(self, item: dict):
        seed = random.randint(0, 99999)
        aug_revisits = []
        for x in item["chip"]:
            random.seed(seed)
            transformed = self.transform(
                image=x.transpose(1, 2, 0), masks=[item["labels"], item["field_ids"]],
            )
            aug_revisits.append(transformed["image"].transpose(2, 0, 1))
        chip = np.stack(aug_revisits)
        if self.shuffle_time:
            ch_arr = list(range(chip.shape[0]))
            random.shuffle(ch_arr)
            chip = chip[ch_arr]
        item["chip"] = chip
        item["labels"] = transformed["masks"][0]
        item["field_ids"] = transformed["masks"][1]

        return item

        # transformed = self.transform(
        #     image=item["chip"],
        #     masks=[item["labels"], item["field_ids"]],
        # )
        # item["chip"] = transformed["image"]
        # item["labels"] = transformed["masks"][0]
        # item["field_ids"] = transformed["masks"][1]
        # return item


def aug_video(vid, tfms):
    seed = random.randint(0, 99999)
    aug_vid = []
    for x in vid:
        random.seed(seed)
        aug_vid.append((tfms(image=np.asarray(x)))["image"])
    return torch.from_numpy(np.stack(aug_vid))


class ItemNoFieldToZero:
    """Converts numpy arrays to tensors all with the same type."""

    def __call__(self, item: dict):
        item["chip"][:, :, item["field_ids"] == 0] = 0
        return item


class RescaleIntensity:
    def __call__(self, item: dict):
        item["chip"] = rescale_intensity(item["chip"], out_range=np.uint8)
        return item


class ShiftLabels:
    def __call__(self, item: dict):
        # NoData label will go from 0 to 255
        item["labels"] = item["labels"] - 1
        return item


class ItemToTensor:
    """Converts numpy arrays to tensors all with the same type."""

    def __init__(self, keys, dtype):
        self._keys = keys
        self._dtype = dtype

    def __call__(self, item: dict):
        for key in self._keys:
            sample = item[key]
            if isinstance(sample, list):
                for i, _ in enumerate(sample):
                    k_i = sample[i]
                    sample[i] = torch.as_tensor(k_i, dtype=self._dtype)
                    sample[i].shape

            else:
                sample = torch.as_tensor(sample, dtype=self._dtype)
            item[key] = sample

        return item


class ItemNormalize:
    def __init__(self, mean, std, keys=["chip"], normalize_class=Normalize):
        self.normalize = normalize_class(mean=mean, std=std)
        self._keys = keys

    def __call__(self, item: dict) -> dict:
        for key in self._keys:
            sample = item[key]
            if isinstance(sample, list):
                for i, _ in enumerate(sample):
                    sample[i] = self.normalize(sample[i])

            else:
                sample = self.normalize(sample)
            item[key] = sample

        return item


def has_clouds(chip):
    """
    heuristic to check if a chip has clouds after normalization
    """
    chip = chip[[0, 1, 2]].transpose(1, 2, 0)
    pctls_check = np.alltrue(
        [np.percentile(chip[:, :, i].flatten(), 95) > 0.5 for i in range(3)]
    )
    imgs_mean = chip.mean(axis=(0, 1))
    mean_check = np.alltrue(imgs_mean > 0.3) or np.alltrue(imgs_mean > 0.1)

    return mean_check or pctls_check


class ItemSetCloudyRevisitsToZero:
    """assumes prior Normalization_numpy"""

    def __call__(self, item: dict) -> dict:
        for i in range(len(item["chip"])):
            if has_clouds(item["chip"][i]):
                item["chip"][i] = 0
        item["chip"] = item["chip"].astype(np.float32)
        return item


class ItemTopNRevisitsNoZeros:
    """Extract top N less saturated revisits of a dask array considering the channel bands."""

    def __init__(self, topn, perc_check=5, channels: Optional[List[int]] = None):
        self._channels = channels
        self._topn = topn
        self._perc_check = perc_check

    def __call__(self, item: dict) -> dict:
        perc = item["perc"]
        if not self._channels:
            self._channels = list(range(perc.shape[1]))
        pband = item["perc"][:, self._channels, :]
        pband_avg = np.mean(pband, axis=(1, 2))
        pband_avgsorted_idx = pband_avg.argsort()
        pband_gt0_sorted_idx = pband_avgsorted_idx[pband_avg[pband_avgsorted_idx] > 0]
        # pband_gt0_sorted_idx_topn = pband_gt0_sorted_idx[: self._topn] TODO: assigned but not used

        percentile_i_larger_zero = pband[:, 0, self._perc_check] > 100
        pband_gt0_sorted_idx_topn_nozeros = pband_gt0_sorted_idx[
            percentile_i_larger_zero
        ]

        item["chip"] = item["chip"][pband_gt0_sorted_idx_topn_nozeros][: self._topn]
        item["mask"] = item["mask"][pband_gt0_sorted_idx_topn_nozeros][: self._topn]
        item["timestamps"] = item["timestamps"][
            pband_gt0_sorted_idx_topn_nozeros[: self._topn]
        ]
        item["perc"] = item["perc"][pband_gt0_sorted_idx_topn_nozeros[: self._topn]]
        return item


class ItemBestRevisitsPerMonth:
    """Get the best images per month for a dask array considering the channel bands."""

    def __init__(
        self,
        perc_check=5,
        channels: Optional[List[int]] = None,
        years: Optional[List[int]] = [2019, 2020],
    ):
        self._channels = channels
        self._perc_check = perc_check
        self.years = years

    def __call__(self, item: dict) -> dict:
        timestamps = item["timestamps"]

        latest = max(timestamps)

        best_images_per_month = []
        for y in range(len(self.years)):
            year = self.years[y]
            total_months = 13
            if latest.year == year:
                total_months = latest.month + 1

            for i in range(1, total_months):  # get the best images for each month
                time_stamps_jan = obtain_time_stamps_in_month(year, timestamps, i)
                pband = item["perc"][time_stamps_jan][:, self._channels]
                pband_avg = np.mean(pband, axis=(1, 2))
                pband_avgsorted_idx = pband_avg.argsort()
                percentile_i_larger_zero = pband[:, 0, self._perc_check] > 100
                pband_gt0_sorted_idx_topn_nozeros = pband_avgsorted_idx[
                    percentile_i_larger_zero
                ]
                indexes_ts_jan = np.where(time_stamps_jan)[0]
                best_image_month = indexes_ts_jan[pband_gt0_sorted_idx_topn_nozeros][0]
                best_images_per_month.append(best_image_month)
        item["chip"] = item["chip"][best_images_per_month]
        item["mask"] = item["mask"][best_images_per_month]
        item["timestamps"] = item["timestamps"][best_images_per_month]
        item["perc"] = item["perc"][best_images_per_month]

        return item


class TimeSeriesQueryAndKey:
    def __init__(self, months: int) -> None:
        self.months = months

    def __call__(self, item):
        m = self.months
        chip = item["chip"]  # (B, C, T, H, W)
        q = chip[:, 0:m]
        k = chip[:, m : m * 2]

        item["q"] = q
        item["k"] = [
            k,
        ]

        return item
        # return torch.stack((q, k), dim=0)


class SliceMonths:
    def __init__(self, months: int, keys: List) -> None:
        self.months = months
        self.keys = keys

    def __call__(self, item: dict) -> dict:
        for key in self.keys:
            item[key] = item[key][:, : self.months]  # assumes (C, T, H, W)
        return item


class Slice:
    def __init__(self, slices: Tuple, keys: List) -> None:
        self.slices = slices
        self.keys = keys

    def __call__(self, item: dict) -> dict:
        for key in self.keys:
            sample = item[key]
            if isinstance(sample, list):
                for i, _ in enumerate(sample):
                    sample[i] = sample[i][self.slices]
            else:
                sample = sample[self.slices]
            item[key] = sample
        return item


class Permute:
    def __init__(self, keys: List[str], dims: List[int]) -> None:
        self.dims = dims
        self.keys = keys

    def __call__(self, item: dict) -> dict:
        for key in self.keys:
            sample = item[key]
            if isinstance(sample, list):
                for i, _ in enumerate(sample):
                    sample[i] = sample[i].permute(*self.dims)
            else:
                sample = sample.permute(*self.dims)
            item[key] = sample
        return item


def obtain_time_stamps_in_month(year, timestamps, i):
    if i < 10:
        start_date = str(year) + "-0" + str(i) + "-01"
    else:
        start_date = str(year) + "-" + str(i) + "-01"

    if i + 1 < 10:
        end_date = str(year) + "-0" + str(i + 1) + "-01"
    else:
        end_date = str(year) + "-" + str(i + 1) + "-01"
    if i == 12:
        end_date = str(year + 1) + "-" + "01" + "-01"

    start_date = datetime.strptime(start_date, "%Y-%m-%d")
    end_date = datetime.strptime(end_date, "%Y-%m-%d")

    month_i_index_s = start_date < timestamps
    month_i_index_e = timestamps < end_date
    month_i_index = month_i_index_s * month_i_index_e
    month_i_timestamps = month_i_index
    return month_i_timestamps


class ItemBands:
    """Extract k bands."""

    def __init__(self, bands):
        self._bands = bands  # example [3,2,1]

    def __call__(self, item: dict) -> dict:
        chip = item["chip"]

        # Assuming patch is zarr
        item["chip"] = chip[:, self._bands]
        return item


class ComputeDaskToNumpy:
    """Compute dask arrays to numpy"""

    def __init__(self, keys: List[str], dtype: Any):
        """Init class


        Args:
            keys (List[str]): The keys to compute to numpy
            dtype (np.dtype): the target numpy dtype
        """
        self._dtype = dtype
        self._keys = keys

    def __call__(self, item: dict):
        for key in self._keys:
            item[key] = item[key].compute().astype(self._dtype)

        return item


class ItemRemoveEmptyRevisits:
    """Removes zero revistis from a numpy array."""

    def __init__(self, channels: Optional[List[int]] = None):
        self._channels = channels

    def __call__(self, item: dict) -> dict:
        chip = item["chip"]  # (T, C, H, W)
        if not self._channels:
            self._channels = list(range(chip.shape[1]))

        ix_nonzero = item["perc"].any(axis=-1).all(axis=1)
        item["chip"] = chip[ix_nonzero]
        item["mask"] = item["mask"][ix_nonzero]
        item["timestamps"] = item["timestamps"][ix_nonzero]
        item["perc"] = item["perc"][ix_nonzero]

        return item


class ItemDropKey:
    """Drops a key from an item"""

    def __init__(self, keylist):
        self.keylist = keylist

    def __call__(self, item: dict) -> dict:
        return {k: v for k, v in item.items() if k not in self.keylist}


class ItemTopNRevisitsWith20pctZerosAtMost:
    """Extract top N less saturated revisits with at most 20% in all bands"""

    def __init__(self, topn):
        self._topn = topn

    def __call__(self, item: dict) -> dict:
        perc = item["perc"]

        # timesteps with at least 80% pixels non zero in all bands
        # 4th position corresponds to the 20% percentile.
        # if 4th position is zero ==> at least 20% of pixels are zero
        # min(axis=1) ==> the minimum observed 20% across all bands
        # only consider timesteps where ALL bands have at most 20% zeros
        valid_timestepsidxs = np.argwhere(perc[:, :, 4].min(axis=1) != 0)[:, 0]

        # valid timesteps with least luminosity (as mean of the percentile profile)
        sorted_valid_timestepsidxs = valid_timestepsidxs[
            np.mean(perc[valid_timestepsidxs], axis=(1, 2)).argsort()
        ]

        topN_timestepsidxs = sorted_valid_timestepsidxs[: self._topn]

        item["chip"] = item["chip"][topN_timestepsidxs]
        item["mask"] = item["mask"][topN_timestepsidxs]
        item["timestamps"] = item["timestamps"][topN_timestepsidxs]
        item["perc"] = item["perc"][topN_timestepsidxs]
        return item


class ItemSecoPrepareAllBands:
    def __call__(self, item):
        # assuming chip contains 3 time steps already selected
        chip = item["chip"]

        t0 = allbands_sentinel2_normalize_to_0_1(chip[0])
        t1 = allbands_sentinel2_normalize_to_0_1(chip[1])
        t2 = allbands_sentinel2_normalize_to_0_1(chip[2])

        q = t0
        k0 = allbands_augment(t1)
        k1 = t2
        k2 = allbands_augment(t0)

        return q.copy(), [k0.copy(), k1.copy(), k2.copy()]


class ItemTimestampsToStr:
    def __call__(self, item: dict):
        if "timestamps" in item.keys():
            item["timestamps"] = [
                t.strftime("%Y-%m-%d_%H:%M:%S") for t in item["timestamps"]
            ]
        return item


class ItemNormalizeAllbands:
    def __call__(self, item):

        chip = item["chip"]
        # if several time steps normalize each one independantly
        if len(chip.shape) > 3:
            item["chip"] = np.r_[[allbands_sentinel2_normalize_to_0_1(i) for i in chip]]

            # if ony one time step is present, extract it and reduce one dim
            if chip.shape[0] == 1:
                item["chip"] = item["chip"][0]
        else:
            item["chip"] = allbands_sentinel2_normalize_to_0_1(chip)

        return item


def allbands_augment(
    k, prob_colorjitter=0.8, prob_gaussianblur=0.5, prob_flip=0.5, verbose=False
):

    k = allbands_random_colorjitter(k, prob_colorjitter, verbose)
    k = allbands_random_gaussian_blur(k, prob_gaussianblur, verbose)
    k = allbands_random_flip(k, prob=prob_flip, verbose=verbose)

    return k


def allbands_random_grayscale(img, prob, verbose=False):
    # input and output are np arrays
    if np.random.random() < prob:
        if verbose:
            print("grayscale")
        img = np.repeat(
            img.mean(axis=0)[None, :, :], repeats=img.shape[0], axis=0,
        ).astype(img.dtype)

    return img


def allbands_sentinel2_normalize_to_0_1(img):
    # assumes: - a 3d structure with channels (bands) in the first dimension
    #          - intensities are in the range of sentinel2 instruments, in (0,10000)
    # rescale_intentity on each band independently
    # input and output are np arrays
    img = img.astype(np.float32)
    for i in range(img.shape[0]):
        img[i] = rescale_intensity(img[i] / 10000)

    return img


def allbands_random_flip(img, prob, verbose=False):
    # assumes a 3d structure with channels (bands) in the first dimension
    # input and output are np arrays
    if np.random.random() < prob:
        if verbose:
            print("random flip")

        # choose to flip hor or vert
        if np.random.random() < 0.5:
            img = img[:, ::-1, :]
        else:
            img = img[:, :, ::-1]

    return img


def allbands_random_colorjitter(img, prob, verbose=False):
    # assumes: - a 3d structure with channels (bands) in the first dimension
    #          - image has been normalized to 0,1
    # performs: - color jitter independantly on each band
    # returns: - an image normalized to 0,1
    # input and output are np arrays
    if np.random.random() < prob:
        if verbose:
            print("color jitter")
        img = (img * 255).astype(np.uint8)
        for i in range(img.shape[0]):
            pimg = Image.fromarray(img[i])
            img[i] = np.array(transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)(pimg))
        img = img.astype(np.float32) / 255

    return img


def allbands_random_gaussian_blur(img, prob, verbose=False):
    # assumes a 3d structure with channels (bands) in the first dimension
    # gaussian blur on each band independantly
    # input and output are np arrays
    if np.random.random() < prob:
        if verbose:
            print("gaussian blur")
        kg = img.copy()
        for i in range(len(kg)):
            kg[i] = gaussian(img[i], sigma=2)
        img = kg
    return img
