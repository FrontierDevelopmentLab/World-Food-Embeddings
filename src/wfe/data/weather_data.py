import logging
import os
import warnings
from datetime import datetime as dt
from datetime import timedelta

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio as rio
import xarray
import xarray as xr
import zarr
from gcsfs import GCSMap
from rasterio.features import rasterize
from skimage.measure import block_reduce
from tqdm import tqdm
from wfe.data import utils
warnings.filterwarnings('ignore')  # ignore truedivide errors in the normalisation

logging.basicConfig(level=logging.INFO)


logger = logging.getLogger('WEATHER-DATA')

# some helper functions for when we are rounding to non-base 10 (e.g. 0.5deg lat/lon)


def baseround(x, base):
    return base * np.round(x/base)


def basefloor(x, base):
    return base * np.floor(x/base)


def baseceil(x, base):
    return base * np.ceil(x/base)


def get_shape_mask(geom, explode_factor, wgs_resolution):
    """ takes a shapely geometry and returns a numpy array mask of the bounds extents.
    Where pixels aren't full returns the portion of the filled in cell.

    Parameters
    ----------

    geom: shapely.geometry
        The shapely geometry in wgs84 coordinates to mask
    explode_factor: int
        A resampling factor for the raster, higher gives more precise coverage in non-full, non-empty pixels
    wgs_resolution: float
        The resolution to rasterise in, e.g. for downstream masking tasks.
    """

    # build a big array to burn in
    # get dimensions first
    L = basefloor(geom.bounds[0], wgs_resolution)
    R = baseceil(geom.bounds[2], wgs_resolution)
    B = basefloor(geom.bounds[1], wgs_resolution)
    T = baseceil(geom.bounds[3], wgs_resolution)

    big_arr = np.zeros(
        (
            int(np.round((T-B)/wgs_resolution))*explode_factor,
            int(np.round((R-L)/wgs_resolution))*explode_factor,
        ), dtype=np.uint8,
    )

    # build an affine transform for the big array
    affine = rio.transform.from_bounds(L, B, R, T, big_arr.shape[1], big_arr.shape[0])

    if geom.type == 'Polygon':
        geom_list = [geom]
    elif geom.type == 'MultiPolygon':
        geom_list = list(geom)

    # burn-in the big array
    rasterize(
        geom_list,
        fill=0,
        default_value=1,
        out=big_arr,
        transform=affine,
    )

    # block-reduce and normalise
    ann = block_reduce(big_arr, (explode_factor, explode_factor), np.sum) / explode_factor / explode_factor
    new_affine = rio.transform.from_bounds(L, B, R, T, ann.shape[1], ann.shape[0])
    return ann, new_affine


def reduce_era5_data(
    t_0,
    xr_era5,
    patch_id,
    geom,
    timestamps,
    variables_features_set,
):

    # get lon_slice, lat_slice for geom
    basin_mask, basin_affine = get_shape_mask(
        geom,
        explode_factor=10,  # explode to a 10x10 grid to get partially-filled pixels
        wgs_resolution=0.1,  # ERA5 land with a 0.1 deg resolution
    )

    # get the data slices
    lon_slice = slice(
        int(np.round((basefloor(geom.bounds[0]+180, 0.1))/0.1)),
        int(np.round((baseceil(geom.bounds[2]+180, 0.1))/0.1)),
    )
    lat_slice = slice(
        int(np.round((180-(baseceil(geom.bounds[3], 0.1)+90))/0.1)),
        int(np.round((180-(basefloor(geom.bounds[1], 0.1)+90))/0.1)),
    )

    # get the time slice
    # get the minimum time
    min_dt = (
        timestamps.min() - timedelta(
            days=int(
                np.abs(
                    min(
                        min(vv2['steps'])
                        for kk, vv in features.items()
                        for kk2, vv2 in vv.items()

                    ),
                ),
            ),
        )
    )

    max_dt = timestamps.max()

    time_slice = slice(int((min_dt - t_0).total_seconds()//3600), int((max_dt - t_0).total_seconds()//3600))

    basin_mask = basin_mask / basin_mask.sum()

    # get the data
    data = {}
    for variable in variables_features_set.keys():

        # get the data
        data[variable] = xr_era5[variable][
            lon_slice, lat_slice,
            time_slice,
        ].transpose('latitude', 'longitude', 'time').values

        # changed masked data to nan
        data[variable][data[variable] < 0] = np.nan

        # flatten spatial dimension
        data[variable] = data[variable].reshape(-1, data[variable].shape[-1])

        nanwhere = np.isnan(data[variable]).all(axis=0)

        longitudinal_mask = (~np.isnan(data[variable]))*basin_mask.reshape(-1, 1)

        longitudinal_mask = longitudinal_mask / longitudinal_mask.sum(axis=0)

        data[variable] = np.nansum(data[variable] * longitudinal_mask, axis=0)

        data[variable][nanwhere] = np.nan

    # now extract features

    records = []

    for timestamp in timestamps:

        timestamp_offset = int((timestamp - min_dt).total_seconds()//3600)  # int from beginning of dataset

        for variable, feature_set in variables_features_set.items():

            for feature_type, feature_params in feature_set.items():

                for step in feature_params['steps']:

                    if feature_type == 'timedeltas':
                        """Gets the value for a given 24-hour period a certain offset from the timestamp"""
                        feature_str = f'timedelta_{step}'
                        step_timestamp = timestamp_offset + step*24  # step is -'ve
                        value = feature_params['operation'][variable](
                            data[variable][step_timestamp:(step_timestamp+24)],
                        )

                    elif feature_type == 'lags':
                        """Gets the cumulative value from the min offset to the timestamp"""
                        feature_str = f'lag_{step}'
                        step_timestamp = timestamp_offset + step*24  # step is -'ve
                        value = np.mean(
                            block_reduce(
                                data[variable][step_timestamp:timestamp_offset], (
                                    24,
                                ), feature_params['operation'][variable],
                            ),
                        )

                    records.append({
                        'patch_id': patch_id,
                        'timestamp': timestamp,
                        'variable': variable,
                        'feature': feature_str,
                        'value': value,
                    })

    return records


def generate_weather_data(
    source_dataset,
    source_patches,
    target_destination,
    era5_source,
    features,
):

    # load the patches
    if not type(source_patches) == gpd.GeoDataFrame:
        logger.info(f'Reading patches from {source_patches}')
        source_patches = gpd.read_file(source_patches).set_index('patch_id')

    # load the source dataset
    logger.info('initialising source dataset')
    root_ds = GCSMap(source_dataset)
    z_ds = zarr.open(root_ds)

    # load the era5 xarray
    logger.info('initialising era5 xr')
    era5_root = GCSMap(era5_source)
    xr_era5 = xr.open_zarr(era5_root).roll(longitude=1800, latitude=0, time=0, roll_coords=True)

    # get timesteps
    logger.info('fetching tile timestamps')
    data_timesteps = {}
    for tile_id in source_patches['tile_name'].unique():

        data_timesteps[tile_id] = pd.to_datetime([el[0:19] for el in z_ds[tile_id]['timestamps'][:]])

    records = []
    for idx, patch in tqdm(source_patches.iterrows(), total=len(source_patches)):

        records += reduce_era5_data(
            t_0=dt(year=1981, month=1, day=1),
            xr_era5=xr_era5,
            patch_id=idx,
            geom=patch['geometry'],
            timestamps=data_timesteps[patch['tile_name']],
            variables_features_set=features,
        )

    logger.info('Saving to cloud')
    record_df = pd.DataFrame(records)

    # save to disk
    record_df.to_parquet(os.path.join(os.getcwd(), os.path.split(target_destination)[1]))

    utils.save_file_to_bucket(
        target_directory=target_destination, source_directory=os.path.join(
            os.getcwd(), os.path.split(target_destination)[1],
        ),
    )

    # remove from disk
    os.remove(os.path.join(os.getcwd(), os.path.split(target_destination)[1]))


if __name__ == '__main__':

    # example useage
    features = {
        kk: {
            'timedeltas': {
                'steps': [-5, -4, -3, -2, -1, 0],
                'units': 'days',
                'operation': {'tp': np.sum, 't2m': np.mean},
            },
            'lags': {'steps': [-5, -10, -30], 'units': 'days', 'operation': {'tp': np.sum, 't2m': np.mean}},
        }
        for kk in ['tp', 't2m']
    }

    generate_weather_data(
        source_dataset='fdl2021-wfe-data-dev/datasets/04_L1_South_England__2019-01-01__2021-05-30',
        source_patches='gs://fdl2021-wfe-data-dev/datasets/' +
        '04_L1_South_England__2019-01-01__2021-05-30/region_patches.gpkg',
        target_destination='gs://fdl2021-wfe-data-dev/test_era5/04_L1_South_England.parquet',
        era5_source='fdl2021-wfe-era5',
        features=features,
    )
