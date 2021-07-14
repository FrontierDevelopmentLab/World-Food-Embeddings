import base64
import json
import os
import traceback
from datetime import datetime
from functools import partial
from io import BytesIO
from time import time
from typing import Optional

import numpy as np
import pandas as pd
import pyproj
import rasterio
import shapely
import zarr
from gcsfs import GCSMap
from google.cloud import bigquery
from google.cloud import storage
from rasterio.windows import Window
from shapely.geometry import Point
from shapely.geometry import Polygon
from shapely.ops import transform
from skimage.transform import resize
    
BANDS = [
    'B01',
    'B02',
    'B03',
    'B04',
    'B05',
    'B06',
    'B07',
    'B08',
    'B8A',
    'B09',
    'B11',
    'B12',
    'mndwi',
    'ndwi',
]

PROJECT = 'fdl-europe-world-food'
bqclient = bigquery.Client()

# ---------------------------------------------------------------
# deployment commands
#
# gcloud functions deploy extract_patches_pubsub --entry-point extract_patches --trigger-topic s2extract --runtime python38 --memory 512 --timeout 540 --region europe-west1
# gcloud functions deploy create_patches_pubsub --entry-point create_patches --trigger-topic s2create --runtime python38 --memory 512 --timeout 540 --region europe-west1
# ---------------------------------------------------------------


class PixelFilter:
    def __init__(self, op, threshold, pct):
        assert op in ['>', '<']
        assert pct > 0 and pct < 1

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


class ElapsedTimes:
    def __init__(self):
        self.start_times = {}
        self.elapsed_times = {}

    def start(self, key):
        self.start_times[key] = time()

    def stop(self, key):
        if key not in self.elapsed_times.keys():
            self.elapsed_times[key] = 0

        if key in self.start_times.keys():
            self.elapsed_times[key] += time() - self.start_times[key]

    def __repr__(self):
        return str(self.elapsed_times)


elapsed_times = ElapsedTimes()


def write_nparray_to_gcp(gs_path: str, array: np.ndarray) -> None:
    client = storage.Client()

    f = BytesIO()
    np.save(f, array)
    f.seek(0)

    bucket_id = gs_path.split('gs://')[-1].split('/')[0]
    bucket = client.get_bucket(bucket_id)

    filename_full_path = gs_path.replace(f'gs://{bucket_id}/', '')
    blob = bucket.blob(filename_full_path)

    blob.upload_from_file(f)


def log_insert(table_name, storage_gs_path, job_id, task_id, msg_type, msg_payload):

    msg_types = ['STARTED', 'FINISHED', 'FAILED']

    assert (
        msg_type in msg_types
    ), f"msg_type '{msg_type}' not allowed. msg_type must be in '{msg_types}' "

    vals = {
        'job_id': job_id,
        'task_id': task_id,
        'storage_gs_path': storage_gs_path,
        'msg_type': msg_type,
        'msg_payload': msg_payload,
        'timestamp': datetime.now().strftime('%Y-%m-%dT%H:%M:%S.%f'),
    }

    print(vals)
    errors = bqclient.insert_rows_json(table_name, [vals])
    if errors != []:
        raise ValueError(
            f'there where {len(errors)} error when inserting. ' + str(errors),
        )


def xlatlon_to_utm(shape, utm_zone):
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


def get_coords(params):
    xlon = params[0]
    xlat = params[1]
    utm_zone = params[2]
    nw = params[3]
    se = params[4]
    tile_pixels_lon = params[5]
    tile_pixels_lat = params[6]
    xp = Point([xlon, xlat])
    up = latlon_to_utm(xp, utm_zone)
    p = np.r_[up.coords][0]

    # nb pixels proportional to the distance in meters to the ne corner
    dx = np.abs(tile_pixels_lon * (p - nw)[0] / (se[0] - nw[0])).astype(int)
    dy = np.abs(tile_pixels_lat * (p - nw)[1] / (nw[1] - se[1])).astype(int)
    return int(dx), int(dy)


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


def get_pixels_xy_coordinates(
    utm_zone: str,
    coords,
    tile_geometry,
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
    elapsed_times.start('get_pixel_coords')

    # extract polygon representing the tile
    tpolygon = Polygon(tile_geometry)
    tpolygon = shapely.geometry.polygon.orient(tpolygon)

    # polygon and coords in UTM (meters)
    upolygon = latlon_to_utm(tpolygon, utm_zone)

    # get polygon corner
    nw, se, _, _ = get_corners(upolygon)

    params = [
        (xlon, xlat, utm_zone, nw, se, tile_pixels_lon, tile_pixels_lat)
        for xlon, xlat in coords
    ]
    res = []
    res = [get_coords(param) for param in params]
    elapsed_times.stop('get_pixel_coords')

    return res


def get_tile_url(base_SAFE_url, band):
    storage_client = storage.Client()
    url_split = base_SAFE_url.split('/')
    bucket_name = url_split[2]
    prefix = {'/'.join(url_split[3:])}
    blobs = storage_client.list_blobs(bucket_name, prefix=prefix)
    
    # look for existing jp2 files within the base_url
    blob_names = [blob.name for blob in blobs if band in blob.name and blob.name.endswith("jp2")]
    blob_name = None
    
    # if there is only one blob then return it
    if len(blob_names)==1:
        blob_name = blob_names[0]
    else: 
        # otherwise return the one with the highest resolution
        for i in blob_names:
            if "_10m." in i:
                blob_name = i; break
            elif "_20m." in i:
                blob_name = i; break
            elif "_60m." in i:
                blob_name = i; break
                
    # if none found just return the first one
    if blob_name is None and len(blob_names)>0:
        blob_name = blob_names[0]
        
    if blob_name is not None:
        print ("returning base url", f'gs://{bucket_name}/{blob_name}')
        return f'gs://{bucket_name}/{blob_name}'

    print ("returning no base url")
    return None


#def get_patch(img_path: str, dy: int, dx: int, patch_size: int) -> np.ndarray:
#    elapsed_times.start('get_patch')
#    with rasterio.open(img_path) as src:
#        w = src.read(1, window=Window(dx, dy, patch_size, patch_size))
#    elapsed_times.stop('get_patch')
#    return w


def get_patch(img_path: str, dy: int, dx: int, patch_size: int, band=None) -> np.ndarray:
    elapsed_times.start('get_patch')
    original_patch_size = patch_size
    scale_factor = {'B01': 6, 
                    'B02': 1, 'B03': 1, 'B04': 1,
                    'B05': 2, 'B06': 2, 'B07': 2,
                    'B08': 1,
                    'B08a': 2,
                    'B09': 6, 'B10': 6,
                    'B11': 2, 'B12': 2
                   }
    
    # downsample coordinates for smaller resolutions
    if band!=None:
        dx = dx // scale_factor[band]
        dy = dy // scale_factor[band]
        patch_size = patch_size // scale_factor[band]
        
    with rasterio.open(img_path) as src:
        w = src.read(1, window=Window(dx, dy, patch_size, patch_size))

    # upsample image from smaller resolutions
    if w.shape[0]!=original_patch_size and w.shape[1]!=original_patch_size:
        w = resize(w, (original_patch_size, original_patch_size), preserve_range=True)        
        
    elapsed_times.stop('get_patch')
    return w


def create_zarr_patch_structure(
    storage_gs_path,
    mgrs_tile,
    patch_id,
    patch_size,
    sensing_times_len,
):
    elapsed_times.start('create_patch_structure')

    tile_group_path = f'{storage_gs_path}/{mgrs_tile}'    
    patch_group_path = f'{tile_group_path}/{patch_id}'
    zarr.open(GCSMap(patch_group_path), mode='a')

    patch_path = f'{patch_group_path}/data'
    zarr.open_array(
        GCSMap(patch_path),
        'w',
        shape=(sensing_times_len, len(BANDS), patch_size, patch_size),
        chunks=(1, 1, patch_size, patch_size),
        dtype=np.uint16
    )

    mask_path = f'{patch_group_path}/mask'
    zarr.open_array(
        GCSMap(mask_path),
        'w',
        shape=(sensing_times_len, len(BANDS)),
        chunks=(1, 1),
        dtype= np.bool
    )
    
    
    elapsed_times.stop('create_patch_structure')


def store_zarr_patch(
    storage_gs_path,
    timestamps,
    mgrs_tile,
    patch_id,
    patch_size,
    sensing_time,
    band,
    patch,
):
    elapsed_times.start('store_patch')
    from gcsfs import GCSMap

    # if patch is smaller than expected patch size simply put in in the top left corner
    expanded_patch = np.zeros((patch_size, patch_size))
    expanded_patch[: patch.shape[0], : patch.shape[1]] = patch

    # store patch
    gspath = f'{storage_gs_path}/{mgrs_tile}/{patch_id}/data'
    g = zarr.open_array(GCSMap(gspath))

    sensing_time_idx = np.where(timestamps == sensing_time)[0][0]
    band_idx = BANDS.index(band.upper())

    g[sensing_time_idx, band_idx, :, :] = expanded_patch
    
    # store mask, assuming mask arrays are created with zero values
    # the mask tells which bands/sensing_times of the patch array 
    # have been filled with values
    gspath = f'{storage_gs_path}/{mgrs_tile}/{patch_id}/mask'
    m = zarr.open_array(GCSMap(gspath))
    m[sensing_time_idx, band_idx] = 1
        
    elapsed_times.stop('store_patch')


def extract_date_from_url(base_SAFE_url: str) -> pd.Timestamp:
    return pd.to_datetime(base_SAFE_url.split('_')[2])


def extract_mgrs_tile_from_url(base_SAFE_url: str) -> str:
    return ''.join(base_SAFE_url.split('/')[-4:-1])


def create_patches(event, context):
    os.environ[
        'GOOGLE_APPLICATION_CREDENTIALS'
    ] = 'fdl-europe-world-food-d8a969ca27ec.json'

    # json_data = base64.b64decode(event['data']).decode('utf-8')
    json_data = base64.b64decode(event['data']).decode('utf-8')
    request_json = json.loads(json_data)
    mgrs_tile = request_json.get('mgrs_tile')
    sensing_times = request_json.get('sensing_times')
    patch_size_m = int(request_json.get('patch_size_m'))
    storage_gs_path = request_json.get('storage_gs_path')
    patch_ids = request_json.get('patch_ids')
    mgrs_tile_geometry = request_json.get('mgrs_tile_geometry')
    tile_pixels_lon = request_json.get('tile_pixels_lon')
    tile_pixels_lat = request_json.get('tile_pixels_lat')
    task_id = request_json.get('task_id')
    job_id = request_json.get('job_id')
    task_tracking_table = request_json.get('task_tracking_table')
    
    log_insert(
        task_tracking_table,
        storage_gs_path,
        job_id,
        task_id,
        'STARTED',
        json.dumps(request_json),
    )

    try:

        # Create timestamps array
        tile_group_path = f'{storage_gs_path}/{mgrs_tile}'
        zarr.open(GCSMap(tile_group_path), mode='a')

        z_dates = zarr.open_array(
            GCSMap(f'{tile_group_path}/timestamps'),
            mode='w',
            shape=(len(sensing_times)),
            chunks=(len(sensing_times)),
            dtype='<U27',
        )
        z_dates[:] = sensing_times
        # extract and store the patches
        for patch_id in patch_ids:
            create_zarr_patch_structure(
                storage_gs_path,
                mgrs_tile,
                patch_id,
                patch_size_m // 10,
                len(sensing_times),
            )

        summary = {'time_' + k: v for k, v in elapsed_times.elapsed_times.items()}
        summary['n_patches_created'] = len(patch_ids)

        log_insert(
            task_tracking_table,
            storage_gs_path,
            job_id,
            task_id,
            'FINISHED',
            json.dumps(summary),
        )

    except Exception as e:
        tb = traceback.format_exc()
        log_insert(task_tracking_table, storage_gs_path, job_id, task_id, 'FAILED', tb)
        raise e

    return


def extract_patches(event, context):

    os.environ[
        'GOOGLE_APPLICATION_CREDENTIALS'
    ] = 'fdl-europe-world-food-d8a969ca27ec.json'

    json_data = base64.b64decode(event['data']).decode('utf-8')
    request_json = json.loads(json_data)
    base_SAFE_url = request_json.get('base_SAFE_url')
    mgrs_tile = request_json.get('mgrs_tile')
    resolution = request_json.get('resolution')
    band = request_json.get('band')
    sensing_time = request_json.get('sensing_time')
    patch_size_m = request_json.get('patch_size_m')
    storage_gs_path = request_json.get('storage_gs_path')
    patches_xy_offsets = request_json.get('patches_xy_offsets')
    mgrs_tile_geometry = request_json.get('mgrs_tile_geometry')
    tile_pixels_lon = request_json.get('tile_pixels_lon')
    tile_pixels_lat = request_json.get('tile_pixels_lat')
    task_id = request_json.get('task_id')
    job_id = request_json.get('job_id')
    task_tracking_table = request_json.get('task_tracking_table')
    filters = request_json.get('filters')
    if filters is None or filters == "":
        filters = []

    log_insert(
        task_tracking_table,
        storage_gs_path,
        job_id,
        task_id,
        'STARTED',
        json.dumps(request_json),
    )

    try:

        filters = [PixelFilter.from_json(i) for i in filters]
        
        nb_patches_skipped = 0
        
        # extract and store the patches
        timestamps = zarr.open_array(
            GCSMap(f'{storage_gs_path}/{mgrs_tile}/timestamps'),
            mode='r',
            dtype='<U27',
        )
        tile_url = get_tile_url(base_SAFE_url, band)
        
        for patch_id, patch_xy_offsets in patches_xy_offsets:
            if tile_url is None:
                continue
                
            patch = get_patch(
                tile_url,
                patch_xy_offsets[1],
                patch_xy_offsets[0],
                patch_size_m // 10,
                band
            )
            skip = [i.filter(patch) for i in filters]
            if np.sum(skip) > 0:
                nb_patches_skipped += 1
                print ("skipping", patch_id)
                continue
            store_zarr_patch(
                storage_gs_path,
                timestamps[:],
                mgrs_tile,
                patch_id,
                patch_size_m // 10,
                sensing_time,
                band,
                patch,
            )

        summary = {'time_' + k: v for k, v in elapsed_times.elapsed_times.items()}
        summary['n_patches_extracted'] = len(patch_id)
        summary['n_patches_skipped'] = nb_patches_skipped

        log_insert(
            task_tracking_table,
            storage_gs_path,
            job_id,
            task_id,
            'FINISHED',
            json.dumps(summary),
        )

    except Exception as e:
        tb = traceback.format_exc()
        log_insert(task_tracking_table, storage_gs_path, job_id, task_id, 'FAILED', tb)
        raise e

    return
