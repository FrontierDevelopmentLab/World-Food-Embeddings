import numpy as np
import zarr
import matplotlib.pyplot as plt
import geopandas as gpd
from gcsfs import GCSMap
from .. import show
from progressbar import progressbar as pbar


class WFEZarrPatch:
    
    def __init__(self, dataset_path, patch_id):
        self.dataset_path = dataset_path
        
        self.tile_name = patch_id[:5]
        self.patch_id = patch_id
        
        self.datapath = f"{dataset_path}/{self.tile_name}/{patch_id}/data"
        self.maskpath = f"{dataset_path}/{self.tile_name}/{patch_id}/mask"
        self.percpath = f"{dataset_path}/{self.tile_name}/{patch_id}/percentiles_0to100_5incr"        
        
        self.perc = None
        self.mask = None
        self.data = None
        
    def __open_zarr__(self, path):
        if path.startswith("gs://"):
            r = zarr.open_array(GCSMap(path))
        else:
            r = zarr.open_array(path)
            
        return r
            
    def get_timestamps(self):
        return list(self.__open_zarr__(f'{self.dataset_path}/{self.tile_name}/timestamps'))

    def get_months(self):
        """
        returns a list of yyyy-mm months present in this patch observations
        """
        list(np.sort(np.unique([i[:7] for i in self.get_timestamps()])))    
        
    def get_perc(self):
        if self.perc is None:
            self.perc = self.__open_zarr__(self.percpath)[:].copy()
        return self.perc

    def get_mask(self):
        if self.mask is None:
            self.mask = self.__open_zarr__(self.maskpath)[:].copy()
        return self.mask

    def get_data(self, yearmonth = None):
        """
        yearmonth: return the data cube only fror a yearmonth, i.e. yearmonth="2021-02"        
        """
        if self.data is None:
            self.data = self.__open_zarr__(self.datapath)[:].copy()
            
        if yearmonth is not None:
            return self.data[[i.startswith(yearmonth) for i in self.get_timestamps()]]
        else:
            return self.data
    
    def get_rgb(self, clip_value=2000, yearmonth=None):
        r = self.get_data(yearmonth=yearmonth)[:,[3,2,1],:,:]
        r[r>clip_value] = clip_value
        r = r/clip_value
        return r
    
    def get_leastN_saturated_timesteps(self, band_nb, topn):
        """
        returns the indexes of the timesteps of a band of a patch
        that have the least saturation but are not zero.
        """
        pband = self.get_perc()[:,band_nb,:]
        pband_avg = pband.mean(axis=1)
        pband_avgsorted_idx = pband_avg.argsort()
        pband_gt0_sorted_idx = pband_avgsorted_idx[pband[pband_avgsorted_idx].mean(axis=1)>1e-2]
        return pband_gt0_sorted_idx[:topn]
    
    def get_histogram(self, band_nb, timestep_nbs=None, maxval=10000, nbins=1000):
        """
        gets the accumulated histogram for a list of timestep_nbs and a band_nb
        
        if timestep_nbs is None all timesteps are considered
        """
        if timestep_nbs is None:
            timestep_nbs = range(self.get_data().shape[0])
        
        if not isinstance(timestep_nbs, list) and not isinstance(timestep_nbs, np.ndarray):
            timestep_nbs = [timestep_nbs]
            
        pixels = np.r_[[self.get_data()[i, band_nb,:, :].flatten() for i in timestep_nbs]].flatten()
        hpixels, _ = np.histogram(pixels, bins=np.linspace(0,maxval,nbins+1))
        return hpixels
            
    def plot_rgb(self, timestep_nbs=None):
        if timestep_nbs is None:
            timestep_nbs = list(range(self.get_data().shape[0]))
            
        show.show([img for img in self.get_rgb()[timestep_nbs]], 
                   title = [i[:19] for i in self.get_timestamps()],
                   columns=10)

    def plot_band(self, band_nb, timestep_nbs=None):
        if timestep_nbs is None:
            timestep_nbs = list(range(self.get_data().shape[0]))
            
        show.show([img for img in self.get_data()[timestep_nbs,band_nb,:,:]], 
                   title = [i[:19] for i in self.get_timestamps()],
                   columns=10)    
        
class WFEZarrDataset:
    
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        fname = f'{dataset_path}/region_patches.gpkg'
        print (f"reading region patches at {fname}")
        self.region_patches =  gpd.read_file(fname)
    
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

        band_hists = np.zeros((14,nbins))
        for _,patch_row in pbar(rp.iterrows(),max_value=len(rp)):

            patch = self.get_patch(patch_row.patch_id)

            # select top 10 of each band to compute dataset mean and std per band
            for band_nb in range(patch.get_data().shape[1]):
                top10 = patch.get_leastN_saturated_timesteps(band_nb, 10)

                hpixels = patch.get_histogram(band_nb, timestep_nbs = top10, nbins=nbins)

                band_hists[band_nb] += hpixels
        return band_hists