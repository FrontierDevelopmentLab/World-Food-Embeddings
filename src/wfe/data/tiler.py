from functools import partial
from typing import Union

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
from pygc import great_circle
from pygc import great_distance
from shapely import geometry
from shapely.ops import transform


def shp_to_geodesic_tiles(shp: Union[geometry.Polygon, geometry.MultiPolygon], patch_size_m: int) -> gpd.GeoDataFrame:
    """Create a geopandas GeoDataFrame for an input shapely Polygon or MultiPolygon

    Args:
        shp (shapely.geometry.Polygon or shapely.geometry.MultiPolygon): input shape with lon,lat wgs84 coordinates
        patch_size_m (int): patch size in meters.
    """

    # get the north-south great circle arc length in m
    NS_arc = great_distance(
        start_latitude=shp.bounds[1],
        start_longitude=shp.bounds[0],
        end_latitude=shp.bounds[3],
        end_longitude=shp.bounds[0],
    )['distance']

    # figure out the latitude step corresponding to an arc length of our patch size
    lat_step = (shp.bounds[3]-shp.bounds[1])/NS_arc * patch_size_m

    # get a list of starting latitudes
    start_lats = np.arange(shp.bounds[1], shp.bounds[3], lat_step).tolist()

    # get the longitudes at an arc length one patch away along 90deg azimuth
    step_1_lons = great_circle(
        distance=patch_size_m,
        azimuth=90,
        latitude=start_lats,
        longitude=shp.bounds[0],
    )['longitude']

    # the differential longitudinal step in degrees at each latitude
    D_lons = step_1_lons - np.array(shp.bounds[0])

    # how many lons to step across at each latitude?
    steps_lons = np.ceil((shp.bounds[2]-shp.bounds[0])/D_lons)

    # compose tile corners
    tile_df = pd.DataFrame(columns=['L', 'R', 'B', 'T'])
    for ii, _B in enumerate(start_lats):
        L = np.arange(steps_lons[ii])*D_lons[ii]+shp.bounds[0]
        R = L+D_lons[ii]
        B = np.ones(int(steps_lons[ii]))*_B
        T = B+lat_step
        tile_df = tile_df.append(pd.DataFrame({'L': L, 'R': R, 'B': B, 'T': T}))

    # make to polygon tiles
    tile_df['geometry'] = tile_df.apply(lambda row: geometry.box(row['L'], row['B'], row['R'], row['T']), axis=1)

    # cast to gpd
    gdf = gpd.GeoDataFrame(tile_df, geometry='geometry')

    # filter out non-intersecting tiles
    gdf = gdf[gdf.intersects(shp)].reset_index().drop(columns=['index', 'L', 'R', 'B', 'T'])

    return gdf


def shp_to_sphmerc_tiles(shp: Union[geometry.Polygon, geometry.MultiPolygon], patch_size_m: int) -> gpd.GeoDataFrame:
    """Create a geopandas GeoDataFrame for an input shapely Polygon or MultiPolygon

    Args:
        shp (shapely.geometry.Polygon or shapely.geometry.MultiPolygon): input shape with lon,lat wgs84 coordinates
        patch_size_m (int): patch size in meters.
    """

    # create reprojection functions for spherical mercator
    crs_wgs84 = pyproj.Proj('+proj=longlat +ellps=WGS84 +datum=WGS84 +no_defs')  # wgs84 with lon/lat coord order
    crs_sphmerc = pyproj.Proj('EPSG:900913')
    reproj_wgs_sphmerc = partial(pyproj.transform, crs_wgs84, crs_sphmerc)

    shp_sphrc = transform(reproj_wgs_sphmerc, shp)  # transform our shape to spherical mercator coords

    # get extents difference and number of tiles
    Dx = shp_sphrc.bounds[2]-shp_sphrc.bounds[0]
    Dy = shp_sphrc.bounds[3]-shp_sphrc.bounds[1]
    Nx = np.ceil(Dx/patch_size_m).astype(int)
    Ny = np.ceil(Dy/patch_size_m).astype(int)

    # arrange into meshgrid
    xx, yy = np.meshgrid(
        np.arange(shp_sphrc.bounds[0], shp_sphrc.bounds[0]+Nx*patch_size_m, patch_size_m),
        np.arange(shp_sphrc.bounds[1], shp_sphrc.bounds[1]+Ny*patch_size_m, patch_size_m),
    )

    # cast into dataframe
    tile_df = pd.DataFrame({'B': yy.flatten(), 'L': xx.flatten()})
    tile_df['T'] = tile_df['B']+patch_size_m
    tile_df['R'] = tile_df['L']+patch_size_m

    # make to polygon tiles
    tile_df['geometry'] = tile_df.apply(lambda row: geometry.box(row['L'], row['B'], row['R'], row['T']), axis=1)

    # cast to gpd
    gdf = gpd.GeoDataFrame(tile_df, geometry='geometry', crs='EPSG:900913')

    # change crs back to wgs84
    gdf = gdf.to_crs('EPSG:4326')

    # filter out non-intersecting tiles
    gdf = gdf[gdf.intersects(shp)].reset_index().drop(columns=['index', 'L', 'R', 'B', 'T'])

    return gdf
