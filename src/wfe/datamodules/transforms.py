from datetime import datetime
from typing import Any
from typing import Dict
from typing import List
from typing import Optional

import dask.array
from datetime import datetime as dt
from datetime import timedelta
import kornia.augmentation as K
import numpy as np
import torch
from numpy.random import RandomState
from PIL import Image
from skimage.exposure import rescale_intensity
from skimage.filters import gaussian
from torchvision import transforms
from torchvision.transforms import Normalize

def maybe_load(item, idxs, vis_saturation, saturation_threshold, _return='array'):
    """
    1. Randomly select from idxs, 
    2. load the array and check the saturation. 
    3. If the saturation doesn't exceed the threshold, return the array and the idx.
    ... else: fail open
    """
    saturation=1
    while (saturation>saturation_threshold):
        
        if len(idxs)>0:
            ## there remains more samples to try
        
            select_idx = np.random.choice(idxs)
            if type(item['chip'])==dask.array.core.Array:
                load_arr = item['chip'][select_idx,...].compute().astype(np.float32)
            else:
                load_arr = item['chip'][select_idx,...]

            saturation = get_saturation(load_arr, vis_saturation)
            idxs.pop(idxs.index(select_idx))
            
        else:
            ### fail wide open
            #print ('no idx',item['patch_id'])
            select_idx = np.random.choice(item['chip'].shape[0])
            
            if type(item['chip'])==dask.array.core.Array:
                load_arr = item['chip'][select_idx,...].compute().astype(np.float32)
            else:
                load_arr = item['chip'][select_idx,...]

            saturation = get_saturation(load_arr, vis_saturation)
    
    if _return=='idx':
        return select_idx
    else:
        return load_arr
    
def get_saturation(arr, vis_threshold):
    return arr.mean()/vis_threshold


class ItemSouthEnglandRegroup:
    """regroup South England labels with larger aggregate groups"""

    def __init__(self, groups: Dict):
        self._groups = groups

    def __call__(self, item: dict):
        new_labels = np.zeros(item['label'].shape, dtype=np.uint8)

        for kk, vv in self._groups.items():
            new_labels[np.isin(item['label'], np.array(vv))] = kk

        item['label'] = new_labels

        return item
    
class ItemSelectSeco:
    """Select the stack samples for SeCo.
    > query (q): a random good timestamp;
    > k0: good, but temporally different
    > k1: naturally auged, temporally different
    > k2: naturally auged, same time
    Don't load them yet!
    """
    
    def __init__(self,     
        perc_channels: List[int] =[0,1], 
        q_min_perc: int = 100, 
        q_max_perc: int = 1000, 
        nat_aug_max_perc: int = 1500, 
        q_min_date: str = '2019-07-01',
        q_max_date:str = '2020-02-01', 
        temp_aug_min_offset_days:int =90,
        temp_aug_max_offset_days:int =180,
        temp_eq_pm_offset_days: int=30,
        vis_saturation:int =3500,
        good_saturation_threshold: int=0.6,
        max_saturation_threshold: int=0.8,
    ):
        self._perc_channels = perc_channels
        self._q_min_perc = q_min_perc
        self._q_max_perc = q_max_perc
        self._nat_aug_max_perc = nat_aug_max_perc
        self._q_min_date = q_min_date
        self._q_max_date = q_max_date
        self._temp_aug_min_offset_days = temp_aug_min_offset_days
        self._temp_aug_max_offset_days = temp_aug_max_offset_days
        self._temp_eq_pm_offset_days = temp_eq_pm_offset_days
        self._vis_saturation = vis_saturation
        self._good_saturation_threshold = good_saturation_threshold
        self._max_saturation_threshold = max_saturation_threshold
        
    def __call__(self,item):
    
        ### reduce the percentage means for the selected perc channels
        perc_means = item['perc'][:,self._perc_channels,:].mean(axis=1)

        ### get the potential query image idx
        q_min_dt = dt.strptime(self._q_min_date, '%Y-%m-%d')
        q_max_dt = dt.strptime(self._q_max_date, '%Y-%m-%d')

        q_idxs = np.where(
            (perc_means[:,0]>=self._q_min_perc) &
            (perc_means[:,0]<self._q_max_perc) &
            (item['timestamps']<q_max_dt) &
            (item['timestamps']>=q_min_dt)
        )[0]

        q_idx = maybe_load(item, q_idxs.tolist(), self._vis_saturation, self._good_saturation_threshold, 'idx')

        ### k0 -> temporally different, good
        q_timestamp = item['timestamps'][q_idx]
        k0_idxs = np.concatenate([
            np.where(
                (perc_means[:,0]>=self._q_min_perc) &
                (perc_means[:,0]<self._q_max_perc) &
                (item['timestamps']<item['timestamps'][q_idx]-timedelta(days=self._temp_aug_min_offset_days)) &
                (item['timestamps']>=item['timestamps'][q_idx]-timedelta(days=self._temp_aug_max_offset_days))
            )[0], # the seasonal before times
            np.where(
                (perc_means[:,0]>=self._q_min_perc) &
                (perc_means[:,0]<self._q_max_perc) &
                (item['timestamps']<item['timestamps'][q_idx]+timedelta(days=self._temp_aug_max_offset_days)) &
                (item['timestamps']>=item['timestamps'][q_idx]+timedelta(days=self._temp_aug_min_offset_days))
            )[0] # the seasonal after times
        ])

        ### k1 -> naturally auged, temporally different
        k1_idxs = np.concatenate([
            np.where(
                (perc_means[:,0]>=self._q_max_perc) &
                (perc_means[:,0]<self._nat_aug_max_perc) &
                (item['timestamps']<item['timestamps'][q_idx]-timedelta(days=self._temp_aug_min_offset_days)) &
                (item['timestamps']>=item['timestamps'][q_idx]-timedelta(days=self._temp_aug_max_offset_days))
            )[0], # the seasonal before times
            np.where(
                (perc_means[:,0]>=self._q_max_perc) &
                (perc_means[:,0]<self._nat_aug_max_perc) &
                (item['timestamps']<item['timestamps'][q_idx]+timedelta(days=self._temp_aug_max_offset_days)) &
                (item['timestamps']>=item['timestamps'][q_idx]+timedelta(days=self._temp_aug_min_offset_days))
            )[0] # the seasonal after times
        ])

        ### k2 -> naturally auged, same time
        k2_idxs = np.where(
            (perc_means[:,0]>=self._q_max_perc) &
            (perc_means[:,0]<self._nat_aug_max_perc) &
            (item['timestamps']<q_timestamp-timedelta(days=self._temp_eq_pm_offset_days)) &
            (item['timestamps']>=q_min_dt+timedelta(days=self._temp_eq_pm_offset_days))
        )[0]


        item['seco_idxs'] = {
            'q':[q_idx],
            'k0':k0_idxs.tolist(),
            'k1':k1_idxs.tolist(),
            'k2':k2_idxs.tolist(),
        }

        return item
    
class ItemLoadSeco:
    
    def __init__(
        self,
        vis_saturation:int =3500,
        good_saturation_threshold:int =0.6,
        max_saturation_threshold:int =0.8,
    ):
        
        self._vis_saturation=vis_saturation
        self._good_saturation_threshold = good_saturation_threshold
        self._max_saturation_threshold=max_saturation_threshold
        
        
    def __call__(self, item):
    
        saturation_thresholds = {
            'q':self._good_saturation_threshold,
            'k0':self._good_saturation_threshold,
            'k1':self._max_saturation_threshold,
            'k2':self._max_saturation_threshold
        }

        seco_arrs = np.stack([
            maybe_load(
                item,
                vv,
                self._vis_saturation,
                saturation_thresholds[kk],
                _return='array',
            ) for kk,vv in item['seco_idxs'].items()
        ])
        

        return seco_arrs[0], [seco_arrs[1], seco_arrs[2], seco_arrs[3]]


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
        chip = item['chip']
        T = chip.shape[0]
        ix_time = self._random_state.choice(range(T), size=self._size, replace=False)
        # Assuming patch is zarr
        item['chip'] = chip[ix_time]
        item['mask'] = item['mask'][ix_time]
        item['timestamps'] = item['timestamps'][ix_time]
        item['perc'] = item['perc'][ix_time]
        return item


class SouthEnglandLabelsDigimapCropNoCrop:
    def __call__(self, item: dict) -> dict:
        item['label'] = (
            (item['label'] == 4) | (item['label'] == 3)
        ) * 1  # as int [0,1]
        return item


class LabelsPctCrop:
    def __call__(self, item: dict, pos_class: int = 1) -> dict:
        item['label'] = (item['label'] == pos_class).mean()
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


class ItemNormalize:
    def __init__(self, mean, std):
        self.normalize = Normalize(mean=mean, std=std)

    def __call__(self, item: dict) -> dict:
        item['chip'] = self.normalize(item['chip'])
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


class ItemBestRevisitsPerMonth:
    """Get the best images per month for a dask array considering the channel bands."""

    def __init__(self, perc_check=5, channels: Optional[List[int]] = None):
        self._channels = channels
        self._perc_check = perc_check

    def __call__(self, item: dict) -> dict:
        timestamps = item['timestamps']

        # years = np.unique([date.year for date in timestamps])
        years = np.array([2019, 2020])
        latest = max(timestamps)

        best_images_per_month = []
        for y in range(len(years)):
            year = years[y]
            total_months = 13
            if latest.year == year:
                total_months = latest.month + 1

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


class TimeSeriesQueryAndKey:
    def __init__(self, months: int) -> None:
        self.months = months

    def __call__(self, item):
        m = self.months
        chip = item['chip']  # (B, C, T, H, W)
        q = chip[:, 0:m]
        k = chip[:, m: m * 2]

        item['q'] = q
        item['k'] = [
            k,
        ]

        return item
        # return torch.stack((q, k), dim=0)


class SliceMonths:
    def __init__(self, months: int) -> None:
        self.months = months

    def __call__(self, item: dict) -> dict:
        item['chip'] = item['chip'][:, : self.months]  # assumes (C, T, H, W)
        return item


class Permute:
    def __init__(self, keys: List[str], dims: List[int]) -> None:
        self.dims = dims
        self.keys = keys

    def __call__(self, item: dict) -> dict:
        for key in self.keys:
            item[key] = item[key].permute(*self.dims)  # (B, C, T, H, W) for the 3D-UNet
        return item


def obtain_time_stamps_in_month(year, timestamps, i):
    if i < 10:
        start_date = str(year) + '-0' + str(i) + '-01'
    else:
        start_date = str(year) + '-' + str(i) + '-01'

    if i + 1 < 10:
        end_date = str(year) + '-0' + str(i + 1) + '-01'
    else:
        end_date = str(year) + '-' + str(i + 1) + '-01'
    if i == 12:
        end_date = str(year + 1) + '-' + '01' + '-01'

    start_date = datetime.strptime(start_date, '%Y-%m-%d')
    end_date = datetime.strptime(end_date, '%Y-%m-%d')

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
        chip = item['chip']
        mask = item['mask']
        perc = item['perc']
        # Assuming patch is zarr
        item['chip'] = chip[:, self._bands]
        item['mask'] = mask[:, self._bands]
        item['perc'] = perc[:, self._bands]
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
        chip = item['chip']  # (T, C, H, W)
        if not self._channels:
            self._channels = list(range(chip.shape[1]))

        ix_nonzero = item['perc'].any(axis=-1).all(axis=1)
        item['chip'] = chip[ix_nonzero]
        item['mask'] = item['mask'][ix_nonzero]
        item['timestamps'] = item['timestamps'][ix_nonzero]
        item['perc'] = item['perc'][ix_nonzero]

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
        perc = item['perc']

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

        item['chip'] = item['chip'][topN_timestepsidxs]
        item['mask'] = item['mask'][topN_timestepsidxs]
        item['timestamps'] = item['timestamps'][topN_timestepsidxs]
        item['perc'] = item['perc'][topN_timestepsidxs]
        return item


class ItemSecoPrepareAllBands:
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

        return q.copy(), [k0.copy(), k1.copy(), k2.copy()]


class ItemNormalizeAllbands:
    def __call__(self, item):

        chip = item['chip']
        if len(chip.shape) > 3:
            chip = chip[0]
        item['chip'] = allbands_sentinel2_normalize_to_0_1(chip)

        return item


def allbands_augment(k, prob_colorjitter=0.8, prob_gaussianblur=0.5, verbose=False):

    k = allbands_random_colorjitter(k, prob_colorjitter, verbose)
    k = allbands_random_gaussian_blur(k, prob_gaussianblur, verbose)
    k = allbands_random_flip(k, prob=1, verbose=verbose)

    return k


def allbands_random_grayscale(img, prob, verbose=False):
    # input and output are np arrays
    if np.random.random() < prob:
        if verbose:
            print('grayscale')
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
            print('random flip')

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
            print('color jitter')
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
            print('gaussian blur')
        kg = img.copy()
        for i in range(len(kg)):
            kg[i] = gaussian(img[i], sigma=2)
        img = kg
    return img
