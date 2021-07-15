import base64
import json
import os
import traceback
from datetime import datetime
from functools import partial
from io import BytesIO
from time import time
from typing import Optional

import dask.array as da
import numpy as np
import pandas as pd
import pyproj
import rasterio
import shapely
import xarray as xr
from google.cloud import bigquery
from google.cloud import storage
from rasterio.windows import Window
from shapely.geometry import Point
from shapely.geometry import Polygon
from shapely.ops import transform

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


def get_tile_url(
    base_SAFE_url: str,
    resolution: str = '10m',
    band: str = 'B02',
) -> Optional[str]:
    """Gets the jp2 image file for a given resolution and band for the given SAFE url

    Args:
        base_SAFE_url (str): base safe url in bucket
            example: gs://gcp-public-data-sentinel-2/L2/<path>.SAFE"
        resolution (str, optional): The resolution of the jp2 image. Defaults to "10m".
        band (str, optional): The Sen2 Band . Defaults to "B02".

    Returns:
        [str]: the jp2 path
    """
    storage_client = storage.Client()
    url_split = base_SAFE_url.split('/')
    bucket_name = url_split[2]
    prefix = {'/'.join(url_split[3:])}
    blobs = storage_client.list_blobs(bucket_name, prefix=prefix)
    for blob in blobs:
        print
        if f'{band.upper()}_{resolution}.jp2' in blob.name:
            return f'gs://{bucket_name}/{blob.name}'
    return None


def get_patch(img_path: str, dy: int, dx: int, patch_size: int) -> np.ndarray:
    print('get_patch', img_path)
    elapsed_times.start('get_patch')
    with rasterio.open(img_path) as src:
        w = src.read(1, window=Window(dx, dy, patch_size, patch_size))
    elapsed_times.stop('get_patch')
    return w


def store_patch(mgrs_tile, pixel_coords, patch, band, sensing_time, gs_path):
    elapsed_times.start('store_patch')
    gs_path = f'{gs_path}/{mgrs_tile}_{pixel_coords}_{patch.shape[0]}x{patch.shape[1]}/{band}-{sensing_time}.npy'
    write_nparray_to_gcp(gs_path, patch)
    elapsed_times.stop('store_patch')


def get_date_index(zarr_path: str, date: str) -> int:

    # Open dataset without loading in memory
    print(zarr_path)
    ds_gcs = xr.open_dataset(
        zarr_path,
        backend_kwargs={'storage_options': {'project': PROJECT, 'token': None}},
        engine='zarr',
    )
    series = ds_gcs.date.to_series()
    return series[series == date].index[0]


def get_band_index(band: str) -> int:
    return BANDS.index(band)


def create_zarr_patch_structure(mgrs_tile, pixel_coords, patch_size, dates, bucket):
    elapsed_times.start('create_patch_structure')
    first_array = da.zeros(
        (len(BANDS), len(dates), patch_size, patch_size),
        chunks=(1, 1, patch_size, patch_size),
        dtype=np.uint16,
    )
    res = None

    data = xr.DataArray(
        first_array,
        dims=('bands', 'timeseries', 'x', 'y'),
        coords={'date': ('timeseries', dates)},
    )
    ds = xr.Dataset({'patch': data})

    try:
        print('Saving to bucket...')
        res = ds.to_zarr(
            f'gs://{bucket}',
            group=f'{mgrs_tile}_{pixel_coords}_{patch_size}',
            mode='w',
        )
    except Exception as e:
        res = None
        print(f'Error creating zarr patch structure {e}')
    elapsed_times.stop('create_patch_structure')
    return res


def store_zarr_patch(mgrs_tile, pixel_coords, patch, band, date, bucket):
    elapsed_times.start('store_patch')
    patch_size = patch.shape[2]
    band_index = get_band_index(band)
    group = f'{mgrs_tile}_{pixel_coords}_{patch_size}'
    date_index = get_date_index(f'{bucket}/{group}', date)
    data = xr.DataArray(patch, dims=('bands', 'timeseries', 'x', 'y'))
    ds = xr.Dataset({'patch': data})
    print(f'Storing patch to {bucket}/{group}')
    ds.to_zarr(
        f'gs://{bucket}',
        group=group,
        region={
            'bands': slice(band_index, band_index + 1),
            'timeseries': slice(date_index, date_index + 1),
        },
    )
    elapsed_times.stop('store_patch')


def extract_date_from_url(base_SAFE_url: str) -> pd.Timestamp:
    return pd.to_datetime(base_SAFE_url.split('_')[2])


def extract_mgrs_tile_from_url(base_SAFE_url: str) -> str:
    return ''.join(base_SAFE_url.split('/')[-4:-1])


def create_patches_pubsub(event, context):
    os.environ[
        'GOOGLE_APPLICATION_CREDENTIALS'
    ] = 'fdl-europe-world-food-d8a969ca27ec.json'

    # json_data = base64.b64decode(event['data']).decode('utf-8')
    json_data = base64.b64decode(event['data']).decode('utf-8')
    request_json = json.loads(json_data)
    mgrs_tile = request_json.get('mgrs_tile')
    sensing_times = request_json.get('sensing_times')
    patch_size_m = request_json.get('patch_size_m')
    storage_gs_path = request_json.get('storage_gs_path')
    patches_coords = request_json.get('patches_coords')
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

        # get the pixel coordinates of the patches
        pixel_coords = get_pixels_xy_coordinates(
            utm_zone=mgrs_tile[:2],
            coords=patches_coords,
            tile_geometry=mgrs_tile_geometry,
            tile_pixels_lon=tile_pixels_lon,
            tile_pixels_lat=tile_pixels_lat,
        )

        # extract and store the patches
        for coords in pixel_coords:
            create_zarr_patch_structure(
                mgrs_tile, coords, patch_size_m // 10, sensing_times, storage_gs_path,
            )

        summary = {'time_' + k: v for k, v in elapsed_times.elapsed_times.items()}
        summary['n_patches_created'] = len(pixel_coords)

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
    patches_coords = request_json.get('patches_coords')
    mgrs_tile_geometry = request_json.get('mgrs_tile_geometry')
    tile_pixels_lon = request_json.get('tile_pixels_lon')
    tile_pixels_lat = request_json.get('tile_pixels_lat')
    task_id = request_json.get('task_id')
    job_id = request_json.get('job_id')
    task_tracking_table = request_json.get('task_tracking_table')
    filters = request_json.get('filters')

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

        # get the pixel coordinates of the patches
        pixel_coords = get_pixels_xy_coordinates(
            utm_zone=mgrs_tile[:2],
            coords=patches_coords,
            tile_geometry=mgrs_tile_geometry,
            tile_pixels_lon=tile_pixels_lon,
            tile_pixels_lat=tile_pixels_lat,
        )

        nb_patches_skipped = 0

        # extract and store the patches
        for coords in pixel_coords:
            patch = get_patch(
                get_tile_url(base_SAFE_url, resolution, band),
                coords[1],
                coords[0],
                patch_size_m // 10,
            )
            skip = [i.filter(patch) for i in filters]
            if np.sum(skip) > 0:
                nb_patches_skipped += 1
                continue
            store_patch(mgrs_tile, coords, patch, band, sensing_time, storage_gs_path)

        summary = {'time_' + k: v for k, v in elapsed_times.elapsed_times.items()}
        summary['n_patches_extracted'] = len(pixel_coords)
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
