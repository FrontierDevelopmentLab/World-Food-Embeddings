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
from wfe.data import tiler
import hashlib
from datetime import datetime
import pkg_resources

def get_s2tiles():
    stream = pkg_resources.resource_stream(__name__, 'resources/S2_tiles.gpkg')        
    return gpd.read_file(stream)    

class S2Tiles:

    def __init__(self, s2tiles = None):
        """
        tile: a record from S2tiles.gpkg
        """
        try:
            if s2tiles is None:
                self.s2tiles = self.__class__.s2tiles
            else:
                self.s2tiles = s2tiles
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
        
        
class PixelFilter:
    
    def __init__(self, op, threshold, pct):
        assert op in ['>', '<']
        assert pct>0 and pct<1
        
        self.op = op
        self.threshold = threshold
        self.pct = pct
        
    def to_json(self):
        return {'op': self.op, 'threshold': self.threshold, 'pct': self.pct}
    
    @classmethod
    def from_json(cls, json):
        return cls(json['op'], json['threshold'], json['pct'])
        
    def filter(self, img):
        """
        for instance if op = '>', threshold = 2000 and pct = 0.6
        returns true if there are more than 60% of the values in img
        are greater than 2000        
        """
        
        expr = f'np.mean(img.flatten(){self.op}{self.threshold})>{self.pct}'
        return eval(expr)
    
    def __repr__(self):
        return f'np.mean(img.flatten(){self.op}{self.threshold})>{self.pct}'
        
        
        
class S2CloudExtractorTask:
    def __init__(self, mgrs_tile, task_type, task_id = None, **kwargs ):
        assert task_type in ["create", "extract"], f"invalid task type '{task_type}'"
        
        self.mgrs_tile = mgrs_tile
        self.task_id = task_id
        self.task_type = task_type
        
        self.values = kwargs
        
    def __setitem__(self, key, value):
        self.values[key] = value
        return self
            
    def __getitem__(self, key):
        if not key in self.values:
            return ""
        else:
            return self.values[key]
                        
    def get_json_request(self):
        
        r = self.values.copy()
        r['task_id'] = self.task_id
        r['mgrs_tile'] = self.mgrs_tile
        r['tile_pixels_lon'] = 10980
        r['tile_pixels_lat'] = 10980            
        return r
            
    def log_insert(self, table_name, msg_type, msg_payload):

        msg_types = [
                      'PARAMS', 'STATUS', 
                      'ELAPSED_TIME_READING', 'ELAPSED_TIME_WRITING', 'ELAPSED_TIME_EXTRACTING',
                    ]

        assert msg_type in msg_types, f"msg_type '{msg_type}' not allowed. msg_type must be in '{msg_types}' "

        if not 'bqclient' in dir(self):
            self.bqclient = bigquery.Client()

        vals = {
                u'task_id': self.task_id, 
                u'mgrs_tile': self.mgrs_tile,
                u'dataset': self.dataset_name,
                u'task_type': self.get_type(),
                u'msg_type': msg_type,
                u'msg_payload': msg_payload,
                u'timestamp': datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%f")
               }    

        errors = self.bqclient.insert_rows_json(table_name, [vals])
        if errors != []:
            print (errors)
            raise ValueError(f"there where {len(errors)} error when inserting")
         
    def __repr__(self):
        if self.task_type == 'create':
            return f"{self['storage_gs_path']}:{self.task_id} {self.mgrs_tile} [{len(self['patches_coords'])} patches], with {len(self['sensing_times_list'])} time steps"
        else:
            return f"{self['storage_gs_path']}:{self.task_id} {self.mgrs_tile} {self['sensing_time']} [{len(self['patches_coords'])} patches] [{self['band']}]"
        
class S2CloudExtractorClient:
    
    def __init__(self, storage_gs_path, region_to_patch, start_date, end_date, patch_size_m, resolution, bands, filters=[]):
        
        self.region_to_patch = region_to_patch
        self.start_date = start_date
        self.end_date = end_date
        self.patch_size_m = patch_size_m 
        self.bigq_client = bigquery.Client()
        self.bands = bands
        self.resolution = resolution
        self.storage_gs_path = storage_gs_path
        
        self.tile_index_table = 'fdl-europe-world-food.SENTINEL_2.L2_INDEX'
        self.task_tracking_table = 'fdl-europe-world-food.SENTINEL_2.cloud_extractor_task_tracking'
            
        self.job_id = hashlib.sha224((str(datetime.today()) + self.storage_gs_path).encode()).hexdigest()[:10]
        self.filters = filters
            
    def get_observations(self, tiles):
        # observations in those tiles in that time range

        # tiles: a dataframe with columns 'mgrs_tile' and 'geometry'
        tile_list = '(' + ', '.join([f"'{i}'" for i in np.unique(tiles.mgrs_tile.values)]) + ')'
        q = (
            f"""SELECT * FROM `{self.tile_index_table}`
                WHERE mgrs_tile IN {tile_list}
                AND sensing_time>='{self.start_date}'
                AND sensing_time<='{self.end_date}'
                """
        )
        query_job = self.bigq_client.query(q)  # API request
        obs = query_job.result().to_dataframe()  # Waits for query to finish
        obs = obs[['mgrs_tile', 'base_url', 'sensing_time']].merge(tiles, on='mgrs_tile')
        return obs            
    
    def create_region_patches(self):
        self.region_patches= tiler.shp_to_utm_tiles(shp = self.region_to_patch.geometry, 
                                                    patch_size_m = self.patch_size_m, 
                                                    s2_path = S2Tiles.s2tiles)

        print (f"there are {len(self.region_patches)} patches in the selected region  ")
            
    def create_patch_specs(self):
        
        print (f"generating patches from {self.start_date} to {self.end_date}")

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
                                          [i[:2] for i in list(t.geometry.convex_hull.boundary.coords)], 
                                          *list(p.coords)[0]])
        tiles_with_coords = pd.DataFrame(tiles_with_coords, columns=['mgrs_tile', 'mgrs_tile_geometry', 'lon', 'lat'])

        # get the observations
        print ("s2 tiles for extraction", list(np.unique(tiles_with_coords.mgrs_tile)), flush=True)
        obs = self.get_observations(tiles_with_coords)

        base_urls = np.unique(obs.base_url)
        print (f"will extract {len(obs)*len(self.bands)} patches in {len(base_urls)} tiles x dates x bands", flush=True)

        # group lat/lon to compute unique locations later on
        obs['latlon'] = obs.lat.astype(str)+'::'+obs.lon.astype(str)
        self.observed_patches = obs
        
    def create_patch_tasks(self, max_patches_per_task=None):
        """
        creates one task per geographical patch, including several dates per patch
        """
        self.init_tasks = []
        print ("creating patch tasks", flush=True)
        task_id = 1
        for mgrs_tile, patches in self.observed_patches.groupby(['mgrs_tile']):

            mgrs_tile_geometry = patches.mgrs_tile_geometry.values[0]

            patches_coords = [[float(i.split('::')[1]), float(i.split('::')[0])] for i in np.unique(patches.latlon.values)]
            max_patches_in_this_baseurl = len(patches_coords) if max_patches_per_task is None else max_patches_per_task
            for patches_coords_chunk in divide_chunks(patches_coords, max_patches_in_this_baseurl):
            
                self.init_tasks.append( 
                    S2CloudExtractorTask(
                                          task_type = 'create',
                                          storage_gs_path = self.storage_gs_path,
                                          mgrs_tile = mgrs_tile, 
                                          sensing_times = list(np.unique(patches.sensing_time.values)),
                                          patches_coords = patches_coords_chunk,
                                          mgrs_tile_geometry = mgrs_tile_geometry,
                                          patch_size_m = self.patch_size_m,
                                          task_tracking_table = self.task_tracking_table,
                                          job_id = self.job_id,
                                          filters = [i.to_json() for i in self.filters]
                                        )
                )

        for task_id,task in enumerate(self.init_tasks):
            id_format = 'I{%s:0%sd}'%(task_id+1, len(str(len(self.init_tasks))))
            task.task_id = eval("f'%s'"%id_format)            

        print (f"created {len(self.init_tasks)} patch initialization tasks")
        

    def create_patch_observation_tasks(self, max_patches_per_task=None):
        """
        creates one task per geographical path and per observation of that task
        """
        self.extraction_tasks = []
        print ("creating patch observations tasks", flush=True)

        for (mgrs_tile, sensing_time), patches in self.observed_patches.groupby(['mgrs_tile', 'sensing_time']):

            assert len(np.unique(patches.mgrs_tile))==1, "a base_url must cover only one tile"

            base_url = patches.base_url.values[0]
            mgrs_tile_geometry = patches.mgrs_tile_geometry.values[0]
            patches_coords = [list(i) for i in patches[['lon', 'lat']].values]
            max_patches_in_this_baseurl = len(patches_coords) if max_patches_per_task is None else max_patches_per_task

            for patches_coords_chunk in divide_chunks(patches_coords, max_patches_in_this_baseurl):
                for band in self.bands:            
                    self.extraction_tasks.append( 
                        S2CloudExtractorTask(
                                              task_type = 'extract',
                                              storage_gs_path = self.storage_gs_path,
                                              base_SAFE_url = base_url,
                                              mgrs_tile = mgrs_tile, 
                                              mgrs_tile_geometry = mgrs_tile_geometry,
                                              sensing_time = sensing_time,
                                              patches_coords = patches_coords_chunk,
                                              band = band,
                                              resolution = self.resolution,
                                              patch_size_m = self.patch_size_m,
                                              task_tracking_table = self.task_tracking_table,
                                              job_id = self.job_id,
                                              filters = [i.to_json() for i in self.filters]
                                           )
                    )
        for task_id,task in enumerate(self.extraction_tasks):
            id_format = 'E{%s:0%sd}'%(task_id+1, len(str(len(self.extraction_tasks))))
            task.task_id = eval("f'%s'"%id_format)            

        print (f"created {len(self.extraction_tasks)} patch extraction tasks")
                
    def check_task_numbers(self):
        """
        there is an init task per patch, each patch contains dates and bands
        there is at least one get task per s2 tile. extraction several patches in one date and one band

        the total number of patches computed from the init tasks must be equal to the total
        number of patches computed from the get tasks
        """
        npatches_extracttasks = np.sum([len(i['patches_coords']) for i in self.extraction_tasks])
        npatches_inittasks  = np.sum([len(i['sensing_times']) * len(i['patches_coords']) for i in self.init_tasks]) * len(self.bands)
        print ("number of extractions", npatches_inittasks, npatches_extracttasks )
        assert npatches_extracttasks == npatches_inittasks, "number of patches in init and get tasks do not match"
        return True

    def check_task_tracking_table(self):
        if not self.bigquery_table_exists(self.task_tracking_table):
            self.create_task_tracking_table()
        else:
            print (f"task tracking table is {self.task_tracking_table}")
    
    def launch_patch_initialization_tasks(self):
        self.check_task_tracking_table()
    
    def bigquery_table_exists(self, full_table_name):

        from google.api_core.exceptions import NotFound
        try:
            self.bigq_client.get_table(full_table_name)
            return True
        except NotFound:
            return False

    def create_task_tracking_table(self):
        # Construct a BigQuery client object.
        client = bigquery.Client()

        # TODO(developer): Set table_id to the ID of the table to create.
        schema = [
            bigquery.SchemaField("timestamp", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("job_id", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("task_id", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("storage_gs_path", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("msg_type", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("msg_payload", "STRING", mode="REQUIRED"), 
        ]

        table = bigquery.Table(self.task_tracking_table, schema=schema)
        table = self.bigq_client.create_table(table)  # Make an API request.
        print(
            "created table {}.{}.{}".format(table.project, table.dataset_id, table.table_id)
        )    
        
async def post(
    session: aiohttp.ClientSession,
    service_url: str, json_data,
    headers,
) -> dict:
    from time import sleep
    sleep(0.1)
    print(f'Posting to {service_url}')
    resp = await session.post(service_url, json=json_data, headers=headers, timeout=600)
    # Note that this may raise an exception for non-2xx responses
    # You can either handle that here, or pass the exception through
    data = await resp.text()
    print(f'Received data for {service_url}: {data}')
    return data


async def run_cloud_functions(service_url, params_dict):
    auth_req = google.auth.transport.requests.Request()
    id_token = google.oauth2.id_token.fetch_id_token(auth_req, service_url)

    headers = {'Authorization': f'Bearer {id_token}', 'Content-Type': 'application/json'}

    async with aiohttp.ClientSession() as session:
        tasks = []
        for params in params_dict:
            print("posting")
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
