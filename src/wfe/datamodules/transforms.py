from datetime import datetime
from typing import Any
from typing import List
from typing import Optional, Tuple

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

from skimage.filters import gaussian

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


class ItemRandomChip:
    """Extract a random chip of a zarr array."""

    def __init__(self, chip_size, seed: int = 1337):
        self._random_state = RandomState(seed)
        self._chip_size = chip_size

    def __call__(self, item: dict) -> dict:
        ps = self._chip_size
        grid_size = chip.shape[-1] // ps
        y, x = self._random_state.randint(grid_size, size=2)
        x = 0
        y = 0
        # Works for both numpy as zarr.
        item['chip'] = item['chip'][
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
        item['label'] = ((item['label'] == 4) | (item['label'] == 3)) * 1  # as int [0,1]
        return item


class LabelsPctCrop:
    def __call__(self, item: dict, pos_class: int = 1) -> dict:
        item['label'] = (item['label'] == pos_class).mean()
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
    """Converts numpy arrays to tensors all with the same type."""

    def __init__(self, keys, dtype):
        self._keys = keys
        self._dtype = dtype

    def __call__(self, item: dict):
        for key in self._keys:
            item[key] = torch.as_tensor(item[key], dtype=self._dtype)

        return item


class ItemDropKey:
    """Drops a key from an item"""

    def __init__(self, keylist):
        self.keylist = keylist

    def __call__(self, item: dict) -> dict:
        return {k: v for k, v in item.items() if k not in self.keylist}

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

    def __init__(self, topn, perc_check=5, channels: Optional[List[int]] = None):
        self._channels = channels
        self._topn = topn
        self._perc_check = perc_check

    def __call__(self, item: dict) -> dict:
        perc = item['perc']
        if not self._channels:
            self._channels = list(range(perc.shape[1]))
        pband = item['perc'][:, self._channels, :]
        pband_avg = np.mean(pband, axis=(1, 2))
        pband_avgsorted_idx = pband_avg.argsort()
        pband_gt0_sorted_idx = pband_avgsorted_idx[pband_avg[pband_avgsorted_idx] > 0]
        # pband_gt0_sorted_idx_topn = pband_gt0_sorted_idx[: self._topn] TODO: assigned but not used

        percentile_i_larger_zero = pband[:, 0, self._perc_check] > 100
        pband_gt0_sorted_idx_topn_nozeros = pband_gt0_sorted_idx[
            percentile_i_larger_zero
        ]

        item['chip'] = item['chip'][pband_gt0_sorted_idx_topn_nozeros][: self._topn]
        item['mask'] = item['mask'][pband_gt0_sorted_idx_topn_nozeros][: self._topn]
        item['timestamps'] = item['timestamps'][
            pband_gt0_sorted_idx_topn_nozeros[: self._topn]
        ]
        item['perc'] = item['perc'][pband_gt0_sorted_idx_topn_nozeros[: self._topn]]
        return item


class ItemTopNRevisitsWith20pctZerosAtMost:
    """Extract top N less saturated revisits with at most 20% in all bands"""

    def __init__(self, topn):
        self._topn = topn

    def __call__(self, item: dict) -> dict:
        perc = item['perc']

        # timesteps with at least 80% pixels non zero in all bands
        # 4th position corresponds to the 20% percentile. 
        # if 4th position is zero ==> at least 20% of pixels are zero
        # min(axis=1) ==> the minimum observed 20% across all bands
        # only consider timesteps where ALL bands have at most 20% zeros
        valid_timestepsidxs = np.argwhere(perc[:,:,4].min(axis=1)!=0)[:,0]

        # valid timesteps with least luminosity (as mean of the percentile profile)
        sorted_valid_timestepsidxs = valid_timestepsidxs[np.mean(perc[valid_timestepsidxs], axis=(1, 2)).argsort()]

        topN_timestepsidxs = sorted_valid_timestepsidxs[:self._topn]

        item['chip'] = item['chip'][topN_timestepsidxs]
        item['mask'] = item['mask'][topN_timestepsidxs]
        item['timestamps'] = item['timestamps'][topN_timestepsidxs]
        item['perc'] = item['perc'][topN_timestepsidxs]
        return item


class ItemBestRevisitsPerMonth:
    """Get the best images per month for a dask array considering the channel bands."""

    def __init__(self, perc_check=5, channels: Optional[List[int]] = None):
        self._channels = channels
        self._perc_check = perc_check

    def __call__(self, item: dict) -> dict:
        timestamps = item['timestamps']

        #years = np.unique([date.year for date in timestamps])
        years = np.array([2019, 2020])
        latest = max(timestamps)

        best_images_per_month = []
        for y in range(len(years)):
            year = years[y]
            total_months = 13
            if latest.year == year:
                total_months = latest.month+1

            for i in range(1, total_months):  # get the best images for each month
                time_stamps_jan = obtain_time_stamps_in_month(year, timestamps, i)
                pband = item['perc'][time_stamps_jan][:, self._channels]
                pband_avg = np.mean(pband, axis=(1, 2))
                pband_avgsorted_idx = pband_avg.argsort()
                percentile_i_larger_zero = pband[:, 0, self._perc_check] > 100
                pband_gt0_sorted_idx_topn_nozeros = pband_avgsorted_idx[
                    percentile_i_larger_zero
                ]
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
        item = {'q':q,
                'k':[k0, k1, k2]}
        #return q, [k0, k1, k2]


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


class ItemNormalize0to255:
    def __call__(self, item):
        img = item['chip'] / 10000
        img = rescale_intensity(img)
        img = np.clip(img * 255.0, 0, 255).astype(np.float32)
        item['chip'] = img
        return item

class ItemImageNetNormalize:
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
        return item


class ItemSecoPrepare_allbands:
    def __call__(self, item):
        # assuming chip contains 3 time steps already selected
        chip = item['chip']

        t0 = allbands_sentinel2_normalize_to_0_1(chip[0])
        t1 = allbands_sentinel2_normalize_to_0_1(chip[1])
        t2 = allbands_sentinel2_normalize_to_0_1(chip[2])

        q = t0
        k0 = allbands_augment(t1)
        k1 = t2
        k2 = allbands_augment(t0)

        #print (f"XX returning q shapes {q.shape}, k0 {k0.shape}, k1 {k1.shape}, k2 {k2.shape}")
        #print (f"XX returning q types  {type(q)}, k0 {type(k0)}, k1 {type(k1)}, k2 {type(k2)}")

        return q.copy(), [k0.copy(), k1.copy(), k2.copy()]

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

    def __init__(self, do_imagenet_normalization=True):
        self.do_imagenet_normalization = do_imagenet_normalization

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

        if self.do_imagenet_normalization:
            q = self.preprocess(q)
            k0 = self.preprocess(k0)
            k1 = self.preprocess(k1)
            k2 = self.preprocess(k2)

        return q, [k0, k1, k2]


class TimeSeriesQueryAndKey:
    def __init__(self, months: int) -> None:
        self.months = months

    def __call__(self, item):
        m = self.months
        chip = item['chip']  # (B, C, T, H, W)
        q = chip[:, 0:m]
        k = chip[:, m:m*2]

        item['q'] = q
        item['k'] = [k,]

        return item
        #return torch.stack((q, k), dim=0)


class SliceMonths:
    def __init__(self, months: int) -> None:
        self.months = months

    def __call__(self, item: dict) -> tuple:
        item['chip'] = item['chip'][:, :self.months]  # assumes (C, T, H, W)
        return item


class Permute:
    def __init__(self, keys: List[str], dims: List[int]) -> None:
        self.dims = dims
        self.keys = keys

    def __call__(self, item: dict) -> tuple:
        for key in self.keys:
            item[key] = item[key].permute(*self.dims)  # (B, C, T, H, W) for the 3D-UNet
        return item


#DEPRECATED
class SupervisedTraining:
    #def __init__(self, months: int) -> None:
        #self.months = months

    def __call__(self, item: dict) -> dict:
        #item['chip'] = item['chip'].permute(1, 0, 2, 3)  # (B, C, T, H, W) for the 3D-UNet
        #item['chip'] = item['chip'][:, :self.months]
        #item['label'] = item['label'].unsqueeze(0)
        return item
        #return item['chip'], item['label']


def normalize_to_255(chip):

    img = chip / 10000
    img = rescale_intensity(img)
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    if len(img.shape)==3:
        img = img.transpose(1, 2, 0)
    img = Image.fromarray(img)
    return img


def obtain_time_stamps_in_month(year, timestamps, i):
    if i < 10:
        start_date = str(year) + '-0' + str(i) + '-01'
    else:
        start_date = str(year) + '-' + str(i) + '-01'

    if i+1 < 10:
        end_date = str(year) + '-0' + str(i + 1) + '-01'
    else:
        end_date = str(year) + '-' + str(i + 1) + '-01'
    if i == 12:
        end_date = str(year+1) + '-' + '01' + '-01'

    start_date = datetime.strptime(start_date, '%Y-%m-%d')
    end_date = datetime.strptime(end_date, '%Y-%m-%d')

    month_i_index_s = start_date < timestamps
    month_i_index_e = timestamps < end_date
    month_i_index = month_i_index_s * month_i_index_e
    month_i_timestamps = month_i_index
    return month_i_timestamps


# -------------------------------------------------
# transformations acting independantly on each band
# for images with any number of bands (channels)
# -------------------------------------------------
def allbands_augment(k, prob_colorjitter=0.8, prob_grayscale=0.2, prob_gaussianblur=0.5, verbose=False):

    k = allbands_random_colorjitter(k, prob_colorjitter, verbose)
    # dont do grayscaling, as it renders all bands with the same value
    # k = allbands_random_grayscale(k, prob_grayscale, verbose)
    k = allbands_random_gaussian_blur(k, prob_gaussianblur, verbose)
    k = allbands_random_flip(k, prob=1, verbose=verbose)

    return k


def allbands_random_grayscale(img, prob, verbose=False):
    # input and output are np arrays
    if np.random.random()<prob:
        if verbose: print("grayscale")
        img = np.repeat(img.mean(axis=0)[None,:,:], repeats=img.shape[0], axis=0).astype(img.dtype)
        
    return img

def allbands_sentinel2_normalize_to_0_1(img):
    # assumes: - a 3d structure with channels (bands) in the first dimension
    #          - intensities are in the range of sentinel2 instruments, in (0,10000)
    # rescale_intentity on each band independently
    # input and output are np arrays
    img = img.astype(np.float32)
    for i in range(img.shape[0]):
        img[i] = rescale_intensity(img[i]/10000)
        
    return img

def allbands_random_flip(img, prob, verbose=False):
    # assumes a 3d structure with channels (bands) in the first dimension
    # input and output are np arrays
    if np.random.random()<prob:
        if verbose: print("random flip")
        
        # choose to flip hor or vert
        if np.random.random()<.5:
            img = img[:,::-1,:]
        else:
            img = img[:,:,::-1]
            
    return img

def allbands_random_colorjitter(img, prob, verbose=False):
    # assumes: - a 3d structure with channels (bands) in the first dimension
    #          - image has been normalized to 0,1
    # performs: - color jitter independantly on each band
    # returns: - an image normalized to 0,1
    # input and output are np arrays
    if np.random.random()<prob:
        if verbose: print("color jitter")
        img = (img*255).astype(np.uint8)
        for i in range(img.shape[0]):
            pimg = Image.fromarray(img[i])
            img[i] = np.array(transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)(pimg))
        img = img.astype(np.float32)/255

    return img

def allbands_random_gaussian_blur(img, prob, verbose=False):
    # assumes a 3d structure with channels (bands) in the first dimension
    # gaussian blur on each band independantly
    # input and output are np arrays
    if np.random.random()<prob:
        if verbose: print("gaussian blur")
        kg = img.copy()
        for i in range(len(kg)):
            kg[i] = gaussian(img[i], sigma=2)
        img = kg
    return img