import geopandas as gpd
import numpy as np
import tqdm
import zarr
from gcsfs import GCSMap
from multiprocessing import Pool

from .. import show
# import matplotlib.pyplot as plt
# from progressbar import progressbar


class WFEZarrPatch:

    def __init__(self, dataset_path, patch_id):
        self.dataset_path = dataset_path

        self.tile_name = patch_id[:5]
        self.patch_id = patch_id

        self.datapath = f'{dataset_path}/{self.tile_name}/{patch_id}/data'
        self.maskpath = f'{dataset_path}/{self.tile_name}/{patch_id}/mask'
        self.percpath = f'{dataset_path}/{self.tile_name}/{patch_id}/percentiles_0to100_5incr'

        self.perc = None
        self.mask = None
        self.data = None

    def __open_zarr__(self, path):
        if path.startswith('gs://'):
            r = zarr.open_array(GCSMap(path))
        else:
            r = zarr.open_array(path)

        return r

    def get_perc(self):
        if self.perc is None:
            self.perc = self.__open_zarr__(self.percpath)[:].copy()
        return self.perc

    def get_mask(self):
        if self.mask is None:
            self.mask = self.__open_zarr__(self.maskpath)[:].copy()
        return self.mask

    def get_data(self):
        if self.data is None:
            self.data = self.__open_zarr__(self.datapath)[:].copy()
        return self.data

    def get_rgb(self, clip_value=2000):
        r = self.get_data()[:, [3, 2, 1], :, :]
        r[r > clip_value] = clip_value
        r = r/clip_value
        return r

    def get_leastN_saturated_timesteps(self, topn):
        """
        returns the indexes of the revisits of a patch
        that have the least saturation but are not zero.
        """
        pband = self.get_perc()[:, 0:13, :]  # percs dims: (dates, bands, percentiles)
        pband_avg = pband.mean(axis=(1, 2))  # saturation index
        pband_avgsorted_idx = pband_avg.argsort()  # dates sorted indices
        pband_gt0_sorted_idx = pband_avgsorted_idx[pband_avg[pband_avgsorted_idx] > 0]
        return pband_gt0_sorted_idx[:topn]

    # def get_leastN_saturated_timesteps(self, band_nb, topn):
    #    """
    #    returns the indexes of the timesteps of a band of a patch
    #    that have the least saturation but are not zero.
    #    """
    #    pband = self.get_perc()[:,band_nb,:]  # percs dims: (dates, bands, percentiles)
    #    pband_avg = pband.mean(axis=1)  # saturation index
    #    pband_avgsorted_idx = pband_avg.argsort() # dates sorted indices
    #    pband_gt0_sorted_idx = pband_avgsorted_idx[pband[pband_avgsorted_idx].mean(axis=1)>0]
    #    return pband_gt0_sorted_idx[:topn]

    def get_histogram(self, band_nb, timestep_nbs=None, maxval=10000, nbins=1000):
        """
        gets the accumulated histogram for a list of timestep_nbs and a band_nb

        if timestep_nbs is None all timesteps are considered
        """
        if timestep_nbs is None:
            timestep_nbs = range(self.get_data().shape[0])

        if not isinstance(timestep_nbs, list) and not isinstance(timestep_nbs, np.ndarray):
            timestep_nbs = [timestep_nbs]

        pixels = np.r_[[self.get_data()[i, band_nb, :, :].flatten() for i in timestep_nbs]].flatten()
        hpixels, _ = np.histogram(pixels, bins=np.linspace(0, maxval, nbins+1))
        return hpixels

    def plot_rgb(self, timestep_nbs=None):
        if timestep_nbs is None:
            timestep_nbs = list(range(self.get_data().shape[0]))

        show.show([img for img in self.get_rgb()[timestep_nbs]], columns=10)

    def plot_band(self, band_nb, timestep_nbs=None):
        if timestep_nbs is None:
            timestep_nbs = list(range(self.get_data().shape[0]))

        show.show([img for img in self.get_data()[timestep_nbs, band_nb, :, :]], columns=10)


class WFEZarrDataset:

    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        fname = f'{dataset_path}/region_patches.gpkg'
        print(f'reading region patches at {fname}')
        self.region_patches = gpd.read_file(fname)

    def get_patch(self, patch_id):
        assert patch_id in self.region_patches.patch_id.values, f"patch '{patch_id}' does not exist"
        return WFEZarrPatch(self.dataset_path, patch_id)

    def get_aggregated_histograms(self, nsamples=None, nbins=1000, topn=10):
        """
        returns the aggregated histograms of the patches in this dataset for all bands

        nsamples:    if None all patches are considered, if an int, a random sample is taken
        nbins:       the number of bins for the histograms
        topn:        only consider the topN least saturated timesteps in each patch in each band

        returns: an array [nbands, nbins] with the aggregated hisg

        """

        if nsamples is None:
            rp = self.region_patches
        else:
            rp = self.region_patches.sample(nsamples)

        band_hists = np.zeros((14, nbins))
        for _, patch_row in tqdm.tqdm(rp.iterrows()):  # ,max_value=len(rp)):

            patch = self.get_patch(patch_row.patch_id)

            # if patch good

            # select top 10 of each band to compute dataset mean and std per band
            top10_ids = patch.get_leastN_saturated_timesteps(topn=10)
            patch_images = patch.get_data()[top10_ids, :, :, :]
            percentage_zeros = np.array([
                np.sum(patch_images[i, 0, :, :] == 0)/(1000*1000)
                for i in range(patch_images.shape[0])
            ])
            images_not_cut = percentage_zeros < 0.05
            if images_not_cut.shape[0] > 0:
                top10_ids = top10_ids[images_not_cut]
                for band_nb in range(patch.get_data().shape[1]):

                    hpixels = patch.get_histogram(band_nb, timestep_nbs=top10_ids, nbins=nbins)

                    band_hists[band_nb] += hpixels
        return band_hists

    def get_aggregated_stats(self, nsamples=None, nbins=1000, topn=10):
        """
        returns the aggregated histograms of the patches in this dataset for all bands

        nsamples:    if None all patches are considered, if an int, a random sample is taken
        nbins:       the number of bins for the histograms
        topn:        only consider the topN least saturated timesteps in each patch in each band

        returns: an array [nbands, nbins] with the aggregated hisg
        
        
        For multiprocessing:
        1) Move your inner loop code to an external function.
        2) from multiprocessing import Pool
        3) Remove loop and add pool map

        """
        from multiprocessing import Pool

        if nsamples is None:
            rp = self.region_patches
        else:
            rp = self.region_patches.sample(nsamples)

        band_sums = np.zeros((14,))
        band_elem = np.zeros((14,))
        
        with Pool() as p:
            res = p.map(get_stats_sums, rp["patch_id"])
        band_sums = np.sum(res)
        
        for _, patch_row in tqdm.tqdm(rp.iterrows()):  # ,max_value=len(rp)):

            patch = self.get_patch(patch_row.patch_id)

            # if patch good

            # select top 10 of each band to compute dataset mean and std per band
            top10_ids = patch.get_leastN_saturated_timesteps(topn=10)
            patch_images = patch.get_data()[top10_ids, :, :, :]
            percentage_zeros = np.array([
                np.sum(patch_images[i, 0, :, :] == 0)/(1000*1000)
                for i in range(patch_images.shape[0])
            ])
            images_not_cut = percentage_zeros < 0.05
            patch_valid = patch_images[images_not_cut]

            num_dates = patch_valid.shape[0]
            band_sums = band_sums + np.sum(patch_valid, axis=(0, 2, 3))
            band_elem = band_elem + num_dates*1000*1000

        means = np.divide(band_sums, band_elem)

        band_sums_std = np.zeros((14,))
        band_elem_std = np.zeros((14,))
        for _, patch_row in tqdm.tqdm(rp.iterrows()):  # ,max_value=len(rp)):

            patch = self.get_patch(patch_row.patch_id)

            # if patch good

            # select top 10 of each band to compute dataset mean and std per band
            top10_ids = patch.get_leastN_saturated_timesteps(topn=10)
            patch_images = patch.get_data()[top10_ids, :, :, :]
            percentage_zeros = np.array([
                np.sum(patch_images[i, 0, :, :] == 0)/(1000*1000)
                for i in range(patch_images.shape[0])
            ])
            images_not_cut = percentage_zeros < 0.05
            patch_valid = patch_images[images_not_cut]

            num_dates = patch_valid.shape[0]

            for b in range(14):
                std_band = np.sum((patch_valid[:, b] - means[b])**2)
                band_sums_std[b] = band_sums_std[b] + std_band

            band_elem_std = band_elem_std + num_dates*1000*1000

        stds = np.divide(band_sums_std, band_elem_std)

        return means, stds
