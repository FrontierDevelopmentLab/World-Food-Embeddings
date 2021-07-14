import logging
from copy import copy
from functools import partial
from typing import Union

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
from joblib import delayed
from pygc import great_circle
from pygc import great_distance
from shapely import geometry
from shapely.ops import cascaded_union
from shapely.ops import transform
from wfe.data.utils import get_utm_epsg
from wfe.data.utils import mParallel
logging.basicConfig(level=logging.INFO)


def transform_worker(geoms, utm_crs, direction='wgs2utm'):
    """A worker to be used with joblib for crs transformations"""

    proj_wgs = pyproj.Proj('+proj=longlat +ellps=WGS84 +datum=WGS84 +no_defs')

    # define the UTM projection using the utm crs
    proj_utm = pyproj.Proj(utm_crs)

    # create reprojection functions using functools.partial
    reproj_wgs_utm = partial(pyproj.transform, proj_wgs, proj_utm)
    reproj_utm_wgs = partial(pyproj.transform, proj_utm, proj_wgs)

    if direction == 'utm2wgs':
        if type(geoms) == list:
            return [transform(reproj_utm_wgs, geom) for geom in geoms]
        else:
            return transform(reproj_utm_wgs, geoms)
    else:
        if type(geoms) == list:
            return [transform(reproj_wgs_utm, geom) for geom in geoms]
        else:
            return transform(reproj_wgs_utm, geoms)


def utm_reprojs(utm_crs):

    proj_wgs = pyproj.Proj('+proj=longlat +ellps=WGS84 +datum=WGS84 +no_defs')

    # define the UTM projection using the utm zone
    proj_utm = pyproj.Proj(utm_crs)

    # create reprojection functions using functools.partial
    reproj_wgs_utm = partial(pyproj.transform, proj_wgs, proj_utm)
    reproj_utm_wgs = partial(pyproj.transform, proj_utm, proj_wgs)

    return {'wgs2utm': reproj_wgs_utm, 'utm2wgs': reproj_utm_wgs}


def shp_to_utm_tiles(
    shp: Union[geometry.Polygon, geometry.MultiPolygon],
    s2_path: Union[str, gpd.GeoDataFrame],
    patch_size_m: int,
    scale_m: int = 10,
) -> gpd.GeoDataFrame:
    """Create a geopandas GeoDataFrame for an input shapely Polygon or MultiPolygon

    Args:
        shp (shapely.geometry.Polygon or shapely.geometry.MultiPolygon): input shape with lon,lat wgs84 coordinates
        patch_size_m (int): patch size in meters.
    """

    def explode_m(utm_geom, patch_size):

        mini_df = pd.DataFrame(columns=['L', 'R', 'B', 'T', 'id_x', 'id_y'])

        utm_bounds = np.round(np.array(utm_geom.bounds), -1)

        Nx = np.ceil((utm_bounds[2] - 9800 - utm_bounds[0]) / patch_size)
        Ny = np.ceil((utm_bounds[3] - 9800 - utm_bounds[1]) / patch_size)

        L = np.arange(utm_bounds[0], utm_bounds[0] + Nx * patch_size, patch_size)
        T = np.arange(utm_bounds[3], utm_bounds[3] - Ny * patch_size, -1 * patch_size)
        id_x = np.arange(L.shape[0])
        id_y = np.arange(T.shape[0])

        L, T = np.meshgrid(L, T)
        L = L.flatten()
        T = T.flatten()

        id_x, id_y = np.meshgrid(id_x, id_y)
        id_x = id_x.flatten().astype(int)
        id_y = id_y.flatten().astype(int)

        R = L + patch_size
        B = T - patch_size

        mini_df = mini_df.append(pd.DataFrame({'L': L, 'R': R, 'B': B, 'T': T, 'id_x': id_x, 'id_y': id_y}))
        mini_df['utm_geom'] = mini_df.apply(lambda row: geometry.box(row['L'], row['B'], row['R'], row['T']), axis=1)
        mini_df['utm_nwp'] = mini_df.apply(lambda row: geometry.Point(row['L'], row['T']), axis=1)

        return mini_df

    logger = logging.getLogger('UTM-Tiler')

    if isinstance(s2_path, str):
        logger.info(f'Reading S2-Tiles from {s2_path}')
        # load the s2_tiles
        s2tiles = gpd.read_file(s2_path)
    else:
        logger.info('using S2-Tiles geodataframe')
        s2tiles = s2_path

    # flatten geometries
    s2tiles['geometry'] = s2tiles['geometry'].apply(
        lambda geom: transform(lambda x, y, z=None: (x, y), cascaded_union(geom)),
    )

    # get intersecting geometries with our shp
    tiles_subset = s2tiles[s2tiles.intersects(shp)].copy(deep=True)

    logger.info(f'Got {len(tiles_subset)} tiles. Converting S2-Tiles to UTM')
    # get epsg code for each tile
    tiles_subset['utm_epsg'] = tiles_subset.apply(
        lambda r: get_utm_epsg(
            r['geometry'].centroid.y, r['geometry'].centroid.x, r['Name'][0:2],
        ), axis=1,
    )

    # get utm geometries for the intersecting tiles
    tiles_subset['utm_geom'] = tiles_subset.apply(
        lambda r: transform_worker(r['geometry'], r['utm_epsg']), axis=1,
    )

    logger.info(f'Exploding UTM tiles with patch_size {patch_size_m}m')
    mini_dfs = []
    for idx, row in tiles_subset.iterrows():

        expl_df = explode_m(row['utm_geom'], patch_size_m)

        expl_df['utm_epsg'] = row['utm_epsg']
        expl_df['tile_name'] = row['Name']
        mini_dfs.append(expl_df)

    # make an exploded dataframe
    expl_tiles = pd.concat(mini_dfs)

    # make a unique_id
    expl_tiles['patch_id'] = expl_tiles[['tile_name', 'id_x', 'id_y']].astype(str).agg('_'.join, axis=1)

    # merge on mgrs tiles
    expl_tiles = pd.merge(
        expl_tiles,
        tiles_subset[['Name', 'utm_geom']].set_index('Name').rename(columns={'utm_geom': 'tile_utm_geom'}),
        how='left',
        left_on='tile_name',
        right_index=True,
    )

    # get pixel-offsets from nwp from top left
    expl_tiles['pixel_offset_x'] = np.round(
        (
            expl_tiles.set_geometry(
                'utm_nwp',
            ).geometry.x - expl_tiles.set_geometry('tile_utm_geom').bounds['minx']
        ) / scale_m,
    ).astype(int)
    expl_tiles['pixel_offset_y'] = np.round(
        (
            expl_tiles.set_geometry(
                'tile_utm_geom',
            ).bounds['maxy'] - expl_tiles.set_geometry('utm_nwp').geometry.y
        ) / scale_m,
    ).astype(int)

    logger.info(f'Transforming patches and points back to WGS84 on {len(expl_tiles)} polygons')
    # cast geoms back to wgs84 parallelised with reprojs dict
    expl_tiles['geom_list'] = mParallel(
        n_jobs=-1,
        verbose=30,
    )(
        delayed(transform_worker)(
            [r['utm_geom'], r['utm_nwp']],
            r['utm_epsg'],
            'utm2wgs',
        ) for idx, r in expl_tiles.iterrows()
    )

    expl_tiles['geom'] = expl_tiles['geom_list'].str[0]
    expl_tiles['nwp'] = expl_tiles['geom_list'].str[1]

    # cast to gdf
    expl_tiles = gpd.GeoDataFrame(expl_tiles, geometry='geom')

    # eliminate fully contained tiles

    logger.info('Eliminating fully-contained tiles.')
    # sort the crs codes from east to west
    sorted_crs_codes = sorted(expl_tiles['utm_epsg'].unique(), key=lambda k: k[-2:], reverse=True)

    # copy the geometry so it can be mutated
    remaining_geometry = copy(shp)

    # from east to west, keep tiles that intersect with the remaining geometry
    for crs_code in sorted_crs_codes:

        # 1. drop intersecting tiles in crs_code that do not intersect with remaining geometry
        expl_tiles = expl_tiles[(expl_tiles['utm_epsg'] != crs_code) | (
            (expl_tiles['utm_epsg'] == crs_code) & (expl_tiles.intersects(remaining_geometry))
        )]

        # 2. remove crs_code tiles from remaining geometry
        remaining_geometry = remaining_geometry.difference(
            expl_tiles.loc[expl_tiles['utm_epsg'] == crs_code, :].buffer(0.0001).unary_union,
        )

    # cleanup so is serialisable
    expl_tiles = expl_tiles.drop(columns=['L', 'R', 'B', 'T', 'id_x', 'id_y', 'geom_list']).set_index('patch_id')

    for cc in ['utm_geom', 'utm_nwp', 'tile_utm_geom', 'nwp']:
        expl_tiles[cc] = expl_tiles[cc].apply(lambda r: geometry.mapping(r))

    return expl_tiles


def shp_to_utm_tiles_sentinelhub(
    shp: Union[geometry.Polygon, geometry.MultiPolygon],
    patch_size_m: int,
) -> gpd.GeoDataFrame:
    """Create a geopandas GeoDataFrame for an input shapely Polygon or MultiPolygon

    Args:
        shp (shapely.geometry.Polygon or shapely.geometry.MultiPolygon): input shapely polygon or
                                                                         multipolygon with lon,lat wgs84 coordinates
        patch_size_m (int): patch size in meters.
    """
    from sentinelhub import CRS, UtmZoneSplitter

    # split the shape using utm zones with sentinelhub's splitter
    utm_zone_splitter = UtmZoneSplitter([shp], CRS.WGS84, (patch_size_m, patch_size_m))

    # get the list of bbox geometries
    bboxes = utm_zone_splitter.get_bbox_list()

    # convert bboxes to WGS84 features and then cast to GeoDataFrame
    gdf = gpd.GeoDataFrame.from_features(
        [
            {
                'geometry': b.transform(CRS.WGS84).geojson,
                'properties': {
                    'utm_geom': b.geojson,
                    'crs': str(b.crs),
                },
            }
            for b in bboxes
        ],
    )

    return gdf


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
    lat_step = (shp.bounds[3] - shp.bounds[1]) / NS_arc * patch_size_m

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
    steps_lons = np.ceil((shp.bounds[2] - shp.bounds[0]) / D_lons)

    # compose tile corners
    tile_df = pd.DataFrame(columns=['L', 'R', 'B', 'T'])
    for ii, _B in enumerate(start_lats):
        L = np.arange(steps_lons[ii]) * D_lons[ii] + shp.bounds[0]
        R = L + D_lons[ii]
        B = np.ones(int(steps_lons[ii])) * _B
        T = B + lat_step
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
    Dx = shp_sphrc.bounds[2] - shp_sphrc.bounds[0]
    Dy = shp_sphrc.bounds[3] - shp_sphrc.bounds[1]
    Nx = np.ceil(Dx / patch_size_m).astype(int)
    Ny = np.ceil(Dy / patch_size_m).astype(int)

    # arrange into meshgrid
    xx, yy = np.meshgrid(
        np.arange(shp_sphrc.bounds[0], shp_sphrc.bounds[0] + Nx * patch_size_m, patch_size_m),
        np.arange(shp_sphrc.bounds[1], shp_sphrc.bounds[1] + Ny * patch_size_m, patch_size_m),
    )

    # cast into dataframe
    tile_df = pd.DataFrame({'B': yy.flatten(), 'L': xx.flatten()})
    tile_df['T'] = tile_df['B'] + patch_size_m
    tile_df['R'] = tile_df['L'] + patch_size_m

    # make to polygon tiles
    tile_df['geometry'] = tile_df.apply(lambda row: geometry.box(row['L'], row['B'], row['R'], row['T']), axis=1)

    # cast to gpd
    gdf = gpd.GeoDataFrame(tile_df, geometry='geometry', crs='EPSG:900913')

    # change crs back to wgs84
    gdf = gdf.to_crs('EPSG:4326')

    # filter out non-intersecting tiles
    gdf = gdf[gdf.intersects(shp)].reset_index().drop(columns=['index', 'L', 'R', 'B', 'T'])

    return gdf
