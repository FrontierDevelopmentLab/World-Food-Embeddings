"""
From Zarr-by-patches, write COG, to bucket.
"""
import logging
logging.basicConfig(level=logging.DEBUG)

import geopandas as gpd
import zarr
from datetime import datetime as dt
import os

from src.wfe.data import save_cog

CLASS_OBS = {
    '2g2np_S2rgb':zg2np_S2rgb,
}

class zg2np_S2rgb:
    """this class is for the raw zarr S2 archive - visualising it in RGB"""
    
    def __init__(self, q_channels, q_min, q_max, dt_min, dt_max, max_saturation, vis_channels):
        self._q_channels=q_channels
        self._q_min = q_min
        self._q_max = q_max
        self._dt_min = dt.strptime(dt_min,'%Y-%m-%d')
        self._dt_max = dt.strptime(dt_max,'%Y-%m-%d')
        self._max_saturation = max_saturation
        self._vis_channels = vis_channels
        
    def __call__(self, z):
        
        ### for each zg, choose a good image to visualise and then return the HWC numpy array.
        
        # get array metadata
        percentages = z['percentage'][:]
        timestamps = z['timestamps'][:]
        
        # map the timestamps and reduce the percentages        
        # timestamps = 
        perc_means = percentages[:,self._q_channels,:].mean(axis=1)
        
        # select good indexes
        filt = (
            (perc_means[:,0]>=self._q_min_perc) &
            (perc_means[:,0]<self._q_max_perc) &
            (timestamps<self._dt_max) &
            (timestamps>=self._dt_min)
        )
        
        q_idx = np.argmin(perc_means[filt,0])
        
        arr = z[q_idx,self._vis_channels,:,:]
        
        return arr
    
def worker(class_ob, params, patches, z_root, gs_root, logger):
    
    ### set up class instance
    class_instance = class_ob(**params)
    
    # run all patches
    for patch in patches:
        logger.info(f'Running patch {patch["patch_id"]}')
        
        # TODO: handle GCFS zarr
        z = zarr.open(os.path.join(z_root,patch['patch_id'])
        
        arr = class_instance(z)
        
        patch_utm_shp = geometry.shape(patch['geom_utm'])
        
            
        geo_profile = {
            'crs':{'init':patch['utm_crs']}
            'transform':rasterio.Affine(10, 0, patch_utm_shp.bounds[0], 0, -10, patch_utm_shp.bounds[3]) 
        }
    
        save_cog(out_np = arr, 
                 path_tiff_save= os.path.join(gs_root,patch['patch_id'])+'.tif', 
                 profile = geo_profile, 
                 tags = None,
                 dir_tmpfiles = "."
        )
        
def zarr_archive_to_cog(patch_gdf, class_ob_name, zarr_root, gs_root, N_workers):
    
    ### load patch_gdf
    if not type(patch_gdf)==gpd.GeoDataFrame:
        patch_gdf = gpd.read_file(patch_gdf)
        
    
    class_params = {
        q_channels=[0,1], 
        q_min=0.5, 
        q_max=0.8, 
        dt_min='2020-06-01', 
        dt_max='2020-09-31', 
        max_saturation=3500, 
        vis_channels=[3,2,1]
    }
    
    chunk_size = len(patch_gdf)//N_workers+1
    
    args = [
        (
            CLASS_OBS[class_ob_name], 
            class_params, 
            patch_gdf.iloc[ii*chunk_size:(ii+1)*chunk_size], 
            zarr_root, 
            gs_root, 
            logging.getLogger(f'WORKER-{ii}')
        )
        for ii in range(N_workers)]
                      
    pool = mp.Pool(N_workers)
    
    pool.starmap(worker, args)
                      