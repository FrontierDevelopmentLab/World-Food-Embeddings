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
import pandas as pd
import pyproj
import shapely
from sentinelhub import CRS
from sentinelhub import UtmZoneSplitter
from shapely import geometry
from shapely.geometry import Point
from shapely.geometry import Polygon
from shapely.ops import transform

from google.cloud import bigquery
from progressbar import progressbar as pbar
from shapely.geometry import Point, Polygon, GeometryCollection

import pkg_resources


class S2Tiles:

    def __init__(self):
        """
        tile: a record from S2tiles.gpkg
        """
        try:
            self.s2tiles = self.__class__.s2tiles
        except:
            print ("loading Sentinel 2 tiles geometries")
            stream = pkg_resources.resource_stream(__name__, 'resources/S2_tiles.gpkg')        
            self.__class__.s2tiles = gpd.read_file(stream)
            self.s2tiles = self.__class__.s2tiles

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

def divide_chunks(l, n):
      
    # looping till length l
    for i in range(0, len(l), n): 
        yield l[i:i + n]
    
class S2CloudExtractorPatchInitTask:
    
    def __init__(self, mgrs_tile, sensing_times_list, patch_coords):
        self.mgrs_tile = mgrs_tile
        self.patch_coords = patch_coords
        self.sensing_times_list = sensing_times_list 
        
    def __repr__(self):
        return f'{self.mgrs_tile} @ ({self.patch_coords}), with {len(self.sensing_times_list)} time steps'

    
class S2CloudExtractorPatchGetTask:
    
    def __init__(self, base_url, mgrs_tile, mgrs_tile_geometry, sensing_time, patches_coords, band):
        self.mgrs_tile = mgrs_tile
        self.base_url = base_url
        self.mgrs_tile_geometry = mgrs_tile_geometry
        self.patches_coords = patches_coords
        self.sensing_time = sensing_time
        self.band = band
        
        
    def __repr__(self):
        return f'{self.mgrs_tile} {self.sensing_time} [{len(self.patches_coords)} patches]'    
    
class S2CloudExtractorClient:
    
    def __init__(self, dataset_name, google_project_id, region_to_patch, start_date, end_date, patch_size_m, bands):
        
        self.dataset_name = dataset_name
        self.region_to_patch = region_to_patch
        self.start_date = start_date
        self.end_date = end_date
        self.patch_size_m = patch_size_m 
        self.bigq_client = bigquery.Client()
        self.google_project_id = google_project_id
        self.bands = bands
            
    def get_observations(self, tiles):
        # observations in those tiles in that time range

        # tiles: a dataframe with columns 'mgrs_tile' and 'geometry'
        tile_list = '(' + ', '.join([f"'{i}'" for i in np.unique(tiles.mgrs_tile.values)]) + ')'
        q = (
            f"""SELECT * FROM `{self.google_project_id}.SENTINEL_2.L2_INDEX`
                WHERE mgrs_tile IN {tile_list}
                AND sensing_time>='{self.start_date}'
                AND sensing_time<='{self.end_date}'
                """
        )
        query_job = self.bigq_client.query(q)  # API request
        obs = query_job.result().to_dataframe()  # Waits for query to finish
        obs = obs[['mgrs_tile', 'base_url', 'sensing_time']].merge(tiles, on='mgrs_tile')
        return obs            
            
    def create_patch_specs(self):
        
        print (f"generating patches from {self.start_date} to {self.end_date}")
        self.region_patches= shp_to_utm_tiles(self.region_to_patch.geometry, patch_size_m=self.patch_size_m)

        print (f"there are {len(self.region_patches)} patches in the selected region  ")

        # get the nw corner of each patch
        print ("getting the corners of each patch", flush=True)
        
        nw_coords = []
        se_coords = []
        for g in pbar(self.region_patches.geometry.values):
            (nw_lon, nw_lat), (se_lon, se_lat), _, _ = get_corners(g)
            nw_coords.append([nw_lon, nw_lat])
            se_coords.append([se_lon, se_lat])

        # get the s2 tiles that contain all patch corners
        s2tiles = S2Tiles()

        print ("getting s2 tiles that contain the patches", flush=True)

        nw_points = [Point(i) for i in nw_coords]
        se_points = [Point(i) for i in se_coords]

        print (f"searching within {len(s2tiles.s2tiles.geometry)} Sentinel 2 tiles", flush=True)
        all_points = GeometryCollection(nw_points + se_points)
        all_points_convex_hull = all_points.convex_hull
        all_tiles = s2tiles.s2tiles[[g.intersects(all_points_convex_hull) \
                                     for g in pbar(s2tiles.s2tiles.geometry.values)]]
        
        # as a point might be covered by several intersecting s2 tiles
        # compute for each point the tiles it intersects
        print (f"specified region intersects with {len(all_tiles)} Sentinel 2 tiles, computing patches", flush=True)
        tiles_with_coords = []
        for _,t in pbar(all_tiles.iterrows(), max_value=len(all_tiles)):
            points_in_tile = [nwp for nwp, sep in zip(nw_points, se_points) if t.geometry.contains(nwp) or t.geometry.contains(sep)]
            for p in points_in_tile:
                tiles_with_coords.append([t.Name, 
                                          list(t.geometry.convex_hull.boundary.coords), 
                                          *list(p.coords)[0]])
        tiles_with_coords = pd.DataFrame(tiles_with_coords, columns=['mgrs_tile', 'mgrs_tile_geometry', 'lon', 'lat'])

        # get the observations
        print ("s2 tiles for extraction", list(np.unique(tiles_with_coords.mgrs_tile)), flush=True)
        obs = self.get_observations(tiles_with_coords)

        base_urls = np.unique(obs.base_url)
        print (f"will extract {len(obs)*len(self.bands)} patches in {len(base_urls)} tiles x dates x bands", flush=True)

        self.s2_patch_set = obs
        
    def create_patch_initialization_tasks(self):
        self.init_tasks = []
        print ("creating patch initialization tasks", flush=True)

        for (mgrs_tile, lon, lat), patch_series in self.s2_patch_set.groupby(['mgrs_tile', 'lon', 'lat']):

            self.init_tasks.append( 
                S2CloudExtractorPatchInitTask(
                                              mgrs_tile, 
                                              list(patch_series.sensing_time.values),
                                              (lon,lat)
                                             )
            )
        print (f"created {len(self.init_tasks)} patch initialization tasks")
        

    def create_patch_get_tasks(self, max_patches_per_task=None):
        self.get_tasks = []
        print ("creating patch retrieval tasks", flush=True)

        for (base_url, sensing_time), patches in self.s2_patch_set.groupby(['base_url', 'sensing_time']):

            assert len(np.unique(patches.mgrs_tile))==1, "a base_url must cover only one tile"

            mgrs_tile = patches.mgrs_tile.values[0]
            mgrs_tile_geometry = patches.mgrs_tile_geometry.values[0]
            patches_coords = [list(i) for i in patches[['lon', 'lat']].values]
            max_patches_in_this_baseurl = len(patches_coords) if max_patches_per_task is None else max_patches_per_task

            for patches_coords_chunk in divide_chunks(patches_coords, max_patches_in_this_baseurl):
                for band in self.bands:            
                    self.get_tasks.append( 
                        S2CloudExtractorPatchGetTask(
                                                      base_url,
                                                      mgrs_tile, 
                                                      mgrs_tile_geometry,
                                                      sensing_time,
                                                      patches_coords_chunk,
                                                      band
                                                     )
                    )
        print (f"created {len(self.get_tasks)} patch retrieval tasks")
        

        
    def check_task_numbers(self):
        """
        there is an init task per patch, each patch contains dates and bands
        there is at least one get task per s2 tile. retrieving several patches in one date and one band

        the total number of patches computed from the init tasks must be equal to the total
        number of patches computed from the get tasks
        """
        npatches_inittasks = np.sum([len(i.patches_coords) for i in self.get_tasks])
        npatches_gettasks  = np.sum([len(i.sensing_times_list) for i in self.init_tasks])*2
        print ("number of extractions", npatches_inittasks, npatches_gettasks )
        assert npatches_gettasks == npatches_inittasks, "number of patches in init and get tasks do not match"
        return True
        
async def post(
    session: aiohttp.ClientSession,
    service_url: str, json_data,
    headers,
) -> dict:
    print(f'Posting to {service_url}')
    resp = await session.post(service_url, json=json_data, headers=headers)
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
