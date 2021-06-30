from typing import Union

import geopandas as gpd
import numpy as np
import pandas as pd
from pygc import great_circle
from pygc import great_distance
from shapely import geometry


def shp_to_geodesic_tiles(shp: Union[geometry.Polygon, geometry.MultiPolygon], patch_size_m: int) -> gpd.GeoDataFrame:
    """Create a geopandas GeoDataFrame for an input shapely Polygon or MultiPolygon

    Args:
        shp (shapely.geometry.Polygon or shapely.geometry.MultiPolygon): input shapely polygon
                                                                         or multipolygon with lon,lat wgs84 coordinates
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
