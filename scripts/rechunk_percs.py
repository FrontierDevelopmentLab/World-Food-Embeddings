import os
import geopandas as gpd
import zarr

from progressbar import progressbar as pbar
from joblib import Parallel, delayed

from wfe.data.utils import mParallel

def process_patch(zpatch):
    percs = zpatch['percentiles_0to100_5incr'][:]        
    cpercs = zpatch.create("percentiles_0to100_5incr_nochunks", 
                          shape=percs.shape, 
                          dtype=percs.dtype, 
                          chunks=False, 
                          overwrite=True)     
    cpercs[:] = percs    
    
    return 1



def rechunk_zarr(gdf_path, zarr_path, n_workers):
    
    gdf = gpd.read_file(gdf_path)
    gdf = gdf.set_index('patch_id')
    
    zg = zarr.open_group(zarr_path)
    
    for ztile_id, ztile in list(zg.groups()):
        print ("\n", ztile_id, flush=True)
        mParallel(n_jobs=n_workers, verbose=30)(delayed(process_patch)(i) for _,i in ztile.groups())
    
    
    
    
    
if __name__=="__main__":
    gdf_path = '/mnt/disks/data/s2_data/03_L1_South_England__2021-01-01__2021-05-30_nofilters/region_patches.gpkg'
    zarr_path = '/mnt/disks/data/s2_data/03_L1_South_England__2021-01-01__2021-05-30_nofilters/'
    n_workers = 8
    
    rechunk_zarr(gdf_path, zarr_path, n_workers)