import json
import os
from functools import partial
from typing import Optional

import dask.array as da
import numpy as np
import pandas as pd
import pyproj
import rasterio
import shapely
import xarray as xr
from google.cloud import storage
from rasterio.windows import Window
from shapely.geometry import Point
from shapely.geometry import Polygon
from shapely.ops import transform
from tqdm import tqdm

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


def get_template(bucket, patch_size):
    ds = xr.open_dataset(
        f'gs://{bucket}/template_{patch_size}',
        backend_kwargs={
            'storage_options': {'project': 'fdl-europe-world-food', 'token': None},
        },
        engine='zarr',
    )
    return ds


def create_patch_structure(mrgs_tile, pixel_coords, patch_size, dates, bucket):

    first_array = da.zeros(
        (14, len(dates), patch_size, patch_size),
        chunks=(1, 1, patch_size, patch_size), dtype=np.uint16,
    )

    data = xr.DataArray(
        first_array,
        dims=('bands', 'timeseries', 'x', 'y'),
        coords={'date': ('timeseries', dates)},
    )
    ds = xr.Dataset({'patch': data})

    try:
        print('Saving to bucket...')
        res = ds.to_zarr(
            f'gs://{bucket}', group=f'{mrgs_tile}_{pixel_coords}_{patch_size}',
            mode='w',
            consolidated=True, compute=False,
        )
    except Exception as e:
        res = None
        print(f'Error creating zarr patch structure {e}')
    return res


def store_patch(mrgs_tile, pixel_coords, patch, band, date, bucket):
    patch_size = patch.shape[2]
    band_index = get_band_index(band)
    group = f'{mrgs_tile}_{pixel_coords}_{patch_size}'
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


def store_tile_to_zarr(mrgs_tile, band, date, tile_array, storage_bucket):
    date_index = get_date_index(f'{storage_bucket}/{mrgs_tile}', date)
    data = xr.DataArray(tile_array, dims=('bands', 'timeseries', 'x', 'y'))
    band_index = get_band_index(band)
    ds = xr.Dataset({'tile': data})
    print(f'Storing patch to {storage_bucket}/{mrgs_tile}')
    ds.to_zarr(
        f'gs://{storage_bucket}',
        group=mrgs_tile,
        region={
            'bands': slice(band_index, band_index + 1),
            'timeseries': slice(date_index, date_index + 1),
        },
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

    # extract polygon representing the tile
    tpolygon = Polygon(tile_geometry)
    tpolygon = shapely.geometry.polygon.orient(tpolygon)

    print('converting tile_geometry to utm...')
    # polygon and coords in UTM (meters)
    upolygon = latlon_to_utm(tpolygon, utm_zone)

    # get polygon corner
    print('Getting polygon corners...')
    nw, se, _, _ = get_corners(upolygon)

    params = [
        (xlon, xlat, utm_zone, nw, se, tile_pixels_lon, tile_pixels_lat)
        for xlat, xlon in coords
    ]
    res = []
    print('Getting patch coords...')
    res = [get_coords(param) for param in params]
    print(res)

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
        if f'{band.upper()}_{resolution}.jp2' in blob.name:
            print(blob.name)
            return f'gs://{bucket_name}/{blob.name}'
    return None


def get_patch(img_path: str, dy: int, dx: int, patch_size: int) -> np.ndarray:
    print('getting path', img_path)
    with rasterio.open(img_path) as src:
        w = src.read(1, window=Window(dx, dy, patch_size, patch_size))
    w = np.expand_dims(w, 0)
    w = np.expand_dims(w, 0)
    return w


def get_tile_array(base_SAFE_url, resolution, band) -> np.ndarray:

    tile_url = get_tile_url(base_SAFE_url, resolution, band)
    print(f'Extracting tile from {base_SAFE_url}')
    with rasterio.open(tile_url) as src:
        w = src.read(1)
    w = np.expand_dims(w, 0)
    w = np.expand_dims(w, 0)
    return w


def extract_date_from_url(base_SAFE_url: str) -> pd.Timestamp:
    return pd.to_datetime(base_SAFE_url.split('_')[2])


def extract_mrgs_tile_from_url(base_SAFE_url: str) -> str:
    return ''.join(base_SAFE_url.split('/')[-4:-1])


def create_tile_structure(mrgs_tile: str, dates: pd.Timestamp, storage_bucket: str):
    first_array = da.zeros(
        (14, len(dates), 10980, 10980),
        chunks=(1, 1, 10980, 10980), dtype=np.uint16,
    )

    data = xr.DataArray(
        first_array,
        dims=('bands', 'timeseries', 'x', 'y'),
        coords={'date': ('timeseries', dates)},
    )
    ds = xr.Dataset({'tile': data})

    try:
        print('Saving to bucket...')
        res = ds.to_zarr(
            f'gs://{storage_bucket}', group=f'{mrgs_tile}',
            mode='w',
            consolidated=True, compute=False,
        )
    except Exception as e:
        res = None
        print(f'Error creating zarr tile structure {e}')
    return res


def store_tile(request):
    """HTTP Cloud Function.
    deploy with:
    gcloud functions deploy create_patch_test --runtime python38
    --trigger-http   --allow-unauthenticated --memory 512
    Args:
        request (flask.Request): The request object.
        <http://flask.pocoo.org/docs/1.0/api/#flask.Request>
    Returns:
        The response text, or any set of values that can be turned into a
        Response object using `make_response`
        <http://flask.pocoo.org/docs/1.0/api/#flask.Flask.make_response>.
    """

    os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = 'fdl-europe-world-food-d8a969ca27ec.json'

    json_data = request.get_json(silent=True)
    request_json = json.loads(json_data)

    base_SAFE_url = request_json.get('base_SAFE_url')
    mrgs_tile = extract_mrgs_tile_from_url(base_SAFE_url)
    band = request_json.get('band')
    resolution = request_json.get('resolution')
    date = extract_date_from_url(base_SAFE_url)

    storage_bucket = request_json.get('storage_bucket')

    print(f'Storing {mrgs_tile} band {band} with resolution {resolution} in tile zarr structure...')

    tile_array = get_tile_array(
        base_SAFE_url,
        resolution,
        band,
    )
    store_tile_to_zarr(mrgs_tile, band, date, tile_array, storage_bucket)

    return f'{mrgs_tile} tile for band {band} at {resolution} stored.'


def create_tile(request):
    """HTTP Cloud Function.
    deploy with:
    gcloud functions deploy create_patch_test --runtime python38
    --trigger-http   --allow-unauthenticated --memory 512
    Args:
        request (flask.Request): The request object.
        <http://flask.pocoo.org/docs/1.0/api/#flask.Request>
    Returns:
        The response text, or any set of values that can be turned into a
        Response object using `make_response`
        <http://flask.pocoo.org/docs/1.0/api/#flask.Flask.make_response>.
    """

    os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = 'fdl-europe-world-food-d8a969ca27ec.json'

    json_data = request.get_json(silent=True)
    request_json = json.loads(json_data)

    base_SAFE_urls = request_json.get('base_SAFE_urls')

    dates = request_json.get('dates')

    dates = list(map(extract_date_from_url, base_SAFE_urls))
    mrgs_tile = extract_mrgs_tile_from_url(base_SAFE_urls[0])

    storage_bucket = request_json.get('storage_bucket')

    print(f'Creating {mrgs_tile} tile zarr structure...')

    create_tile_structure(
        mrgs_tile,
        dates,
        storage_bucket,
    )

    return f'{mrgs_tile} tile structure created.'


def create_patches(request):
    """HTTP Cloud Function.
    deploy with:
    gcloud functions deploy create_patch_test --runtime python38
    --trigger-http   --allow-unauthenticated --memory 512
    Args:
        request (flask.Request): The request object.
        <http://flask.pocoo.org/docs/1.0/api/#flask.Request>
    Returns:
        The response text, or any set of values that can be turned into a
        Response object using `make_response`
        <http://flask.pocoo.org/docs/1.0/api/#flask.Flask.make_response>.
    """

    os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = 'fdl-europe-world-food-d8a969ca27ec.json'

    json_data = request.get_json(silent=True)
    request_json = json.loads(json_data)
    create_structure = request_json.get('create_structure')
    base_SAFE_url = request_json.get('base_SAFE_url')
    mrgs_tile = request_json.get('mrgs_tile')
    resolution = request_json.get('resolution')
    band = request_json.get('band')
    date = request_json.get('date')
    patch_size = request_json.get('patch_size')
    if create_structure:
        dates = request_json.get('dates')
    storage_bucket = request_json.get('storage_bucket')
    coords = request_json.get('coords')
    tile_geometry = request_json.get('tile_geometry')
    tile_pixels_lon = request_json.get('tile_pixels_lon')
    tile_pixels_lat = request_json.get('tile_pixels_lat')    # --- RLX TEST END ----

    # Now, new data can be appended to the existing dataset
    pixel_coords = get_pixels_xy_coordinates(
        utm_zone=mrgs_tile[:2],
        coords=coords,
        tile_geometry=tile_geometry,
        tile_pixels_lon=tile_pixels_lon,
        tile_pixels_lat=tile_pixels_lat,
    )
    if create_structure:
        print('Creating zarr patch structure if it is the first one...')
        for coords in tqdm(pixel_coords):
            create_patch_structure(
                mrgs_tile,
                coords,
                patch_size,
                dates,
                storage_bucket,
            )
    else:
        print('Extracting patches from jp2 file...')
        for coords in tqdm(pixel_coords):
            patch = get_patch(
                get_tile_url(base_SAFE_url, resolution, band),
                coords[1],
                coords[0],
                patch_size,
            )
            store_patch(mrgs_tile, coords, patch, band, date, storage_bucket)

    return 'Run completed.'
