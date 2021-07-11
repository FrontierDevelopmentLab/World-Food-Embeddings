import asyncio
import json
from functools import partial
from typing import List
from typing import Union

import aiohttp
import geopandas as gpd
import google.auth.transport.requests
import google.oauth2.id_token
import numpy as np
import pyproj
import shapely
from sentinelhub import CRS
from sentinelhub import UtmZoneSplitter
from shapely import geometry
from shapely.geometry import Point
from shapely.geometry import Polygon
from shapely.ops import transform


class S2Tiles:

    def __init__(self, s2tiles_file):
        """
        tile: a record from S2tiles.gpkg
        """
        self.s2tiles_file = s2tiles_file
        self.s2tiles = gpd.read_file(s2tiles_file)

    def get_tiles(self, xlat, xlon):
        r = self.s2tiles[[i.contains(Point([xlon, xlat])) for i in self.s2tiles.geometry.values]]
        return r


def get_pixel_xy_coordinate(
        utm_zone: str,
        xlat: float,
        xlon: float,
        tile_geometry: List,
        tile_pixels_lon: int = 10980,
        tile_pixels_lat: int = 10980,
):
    """
    Retrieves the pixel coordinates of a lat/lon position within a sentinel 2 mgr_tile.
    It computes the distance in meters (euclidean) of the lat/lon position with respect
    to the nw corner of the tile and computes the pixel position corresponding in
    proportion to the size in meters of the tile.

    utm_zone: the utm zone of the tile (first 2 chars of tile name
    tile_geometry: list of coordinate pairs lon/lat
    """

    # extract polygon representing the tile
    tpolygon = Polygon(tile_geometry)
    tpolygon = shapely.geometry.polygon.orient(tpolygon)

    # polygon and coords in UTM (meters)
    upolygon = latlon_to_utm(tpolygon, utm_zone)

    # get polygon corner
    nw, se, _, _ = get_corners(upolygon)

    # query point in meters in this utm zone
    xp = Point([xlon, xlat])
    up = latlon_to_utm(xp, utm_zone)
    p = np.r_[up.coords][0]

    # nb pixels proportional to the distance in meters to the ne corner
    dx = np.abs(tile_pixels_lon * (p - nw)[0] / (se[0] - nw[0])).astype(int)
    dy = np.abs(tile_pixels_lat * (p - nw)[1] / (nw[1] - se[1])).astype(int)

    return dy, dx


def latlon_to_utm(shape, utm_zone):
    """
    transforms the coordinates of a shapely shape from lon/lat to
    a specifc UTM band
    """
    proj_wgs = pyproj.Proj('+proj=longlat +ellps=WGS84 +datum=WGS84 +no_defs')

    # define the UTM projection using the utm zone
    proj_utm = pyproj.Proj(proj='utm', zone=utm_zone, ellps='WGS84')

    # create reprojection functions using functools.partial
    reproj_wgs_utm = partial(pyproj.transform, proj_wgs, proj_utm)

    # transform into utm coordinates
    r = transform(reproj_wgs_utm, shape)

    return r


def utm_to_latlon(shape, utm_zone):
    """
    transforms the coordinates of a shapely shape from utm to lat/lon
    """
    proj_wgs = pyproj.Proj('+proj=longlat +ellps=WGS84 +datum=WGS84 +no_defs')

    # define the UTM projection using the utm zone
    proj_utm = pyproj.Proj(proj='utm', zone=utm_zone, ellps='WGS84')

    # create reprojection functions using functools.partial
    reproj_utm_wgs = partial(pyproj.transform, proj_utm, proj_wgs)

    # transform into utm coordinates
    r = transform(reproj_utm_wgs, shape)

    return r


def shp_to_utm_tiles(shp: Union[geometry.Polygon, geometry.MultiPolygon], patch_size_m: int) -> gpd.GeoDataFrame:
    """Create a geopandas GeoDataFrame for an input shapely Polygon or MultiPolygon

    Args:
        shp (shapely.geometry.Polygon or shapely.geometry.MultiPolygon): input shapely polygon or
                                                                         multipolygon with lon,lat wgs84 coordinates
        patch_size_m (int): patch size in meters.
    """

    # split the shape using utm zones with sentinelhub's splitter
    utm_zone_splitter = UtmZoneSplitter([shp], CRS.WGS84, (patch_size_m, patch_size_m))

    # get the list of bbox geometries
    bboxes = utm_zone_splitter.get_bbox_list()

    # convert bboxes to WGS84 features and then cast to GeoDataFrame
    gdf = gpd.GeoDataFrame.from_features(
        [{'geometry': b.transform(CRS.WGS84).geojson, 'properties': {}} for b in bboxes],
    )

    return gdf


def get_corners(upolygon):
    """
    computes the ne, sw coordinates of a squaren (polygon)
    """
    ucoords = np.r_[list(upolygon.boundary.coords)][:, :2]

    # removes last coord if the same as first one (closed polygon)
    if np.allclose(ucoords[0], ucoords[-1]):
        ucoords = ucoords[:-1]

    # coords wrt to centroid (so that we can find the nw and se corners)
    ucentroid = ucoords.mean(axis=0)
    ocoords = ucoords - ucentroid

    # nw and se corners
    nw = ucoords[np.argwhere((ocoords[:, 0] < 0) & (ocoords[:, 1] > 0))[0, 0]]
    se = ucoords[np.argwhere((ocoords[:, 0] > 0) & (ocoords[:, 1] < 0))[0, 0]]
    ne = ucoords[np.argwhere((ocoords[:, 0] > 0) & (ocoords[:, 1] > 0))[0, 0]]
    sw = ucoords[np.argwhere((ocoords[:, 0] < 0) & (ocoords[:, 1] < 0))[0, 0]]

    return nw, se, ne, sw


def get_observations(project_id, bigq_client, tiles, xstart_date, xend_date):
    # observations in those tiles in that time range

    # tiles: a dataframe with columns 'mgrs_tile' and 'geometry'
    tile_list = '(' + ', '.join([f"'{i}'" for i in np.unique(tiles.mgrs_tile.values)]) + ')'
    q = (
        f"""SELECT * FROM `{project_id}.SENTINEL_2.L2_INDEX`
            WHERE mgrs_tile IN {tile_list}
            AND sensing_time>='{xstart_date}'
            AND sensing_time<='{xend_date}'
            """
    )
    query_job = bigq_client.query(q)  # API request
    obs = query_job.result().to_dataframe()  # Waits for query to finish
    obs = obs[['mgrs_tile', 'base_url']].merge(tiles, on='mgrs_tile')
    return obs


async def post(
    session: aiohttp.ClientSession,
    service_url: str, json_data,
    headers,
) -> dict:
    print(f'Posting to {service_url}')
    resp = await session.post(service_url, json=json_data, headers=headers, timeout=600)
    # Note that this may raise an exception for non-2xx responses
    # You can either handle that here, or pass the exception through
    data = await resp.text()
    print(f'Received data for {service_url}')
    return data


async def run_cloud_functions(service_url, params_dict):
    auth_req = google.auth.transport.requests.Request()
    id_token = google.oauth2.id_token.fetch_id_token(auth_req, service_url)

    headers = {'Authorization': f'Bearer {id_token}', 'Content-Type': 'application/json'}

    async with aiohttp.ClientSession() as session:
        tasks = []
        for params in params_dict:
            tasks.append(
                post(
                    session=session,
                    service_url=service_url,
                    json_data=json.dumps(params), headers=headers,
                ),
            )
        # asyncio.gather() will wait on the entire task set to be
        # completed.  If you want to process results greedily as they come in,
        # loop over asyncio.as_completed()
        htmls = await asyncio.gather(*tasks, return_exceptions=True)
        return htmls
