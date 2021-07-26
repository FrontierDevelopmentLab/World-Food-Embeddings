"""
This script contains all the utility functions that are not specific to a particular kind of dataset.
These are mainly used for explorations, testing, and demonstrations.
"""
import json
import math
import os
import pickle
import subprocess
import sys
from dataclasses import dataclass
from dataclasses import field
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
from typing import Union

from datetime import datetime

import geopandas as gpd
import numpy as np
import pyproj
import rasterio
import rioxarray
import shapely
import xarray
from google.cloud import storage
from joblib import Parallel
from shapely.geometry import Point
from shapely.geometry import Polygon
from shapely.ops import cascaded_union
from shapely.ops import transform


# HOME = str(Path.home())

CLASS_LAND_COPERNICUSEMSHYDRO = [
    'BH090-Land Subject to Inundation',
    'BA030-Island',
    'BA010-Coastline',
]


class mParallel(Parallel):
    """
    Substitutes joblib.Parallel with more verbose progress information.
    """

    def _print(self, msg, msg_args):
        if self.verbose > 10:
            fmsg = f'[{self}]: {msg % msg_args}'
            sys.stdout.write('\r ' + fmsg)
            sys.stdout.flush()


class LRUCache: 
    """
    Least Recently Used (set or get) Cache    
    
    keeps a keyd list of objects up to a maximum capacity
    removing the oldest used ones when reached max capacity
    """

    def __init__(self, max_capacity=1000):

        self.last_access = {}     # key: timestamp
        self.last_access_inv = {} # timestamp: key
        self.data = {}            # key: object
        
        self.max_capacity = max_capacity

    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, key):
        
        if key in self.data.keys():
            # remove last access
            t = self.last_access[key]
            del(self.last_access_inv[t])
            del(self.last_access[key])
        
            # register access time
            t = datetime.now()
            self.last_access[key] = t
            self.last_access_inv[t] = key
            
            # get object
            return self.data[key]
        
        else:
            return None
        
    def __setitem__(self, key, obj):
        
        if len(self.data)>=self.max_capacity-1 and not key in self.data.keys():
            # remove oldest if necessary
            for i in range(len(self.data)-self.max_capacity+1):
                last_date = np.min(list(self.last_access_inv.keys()))
                last_key = self.last_access_inv[last_date]
                del(self.data[last_key])
                del(self.last_access[last_key])
                del(self.last_access_inv[last_date])
        
        
        t = datetime.now()
        
        # remove last access for this object
        if key in self.data.keys():
            tx = self.last_access[key]
            del(self.last_access_inv[tx])
            del(self.last_access[key])

        # store object and access time
        self.data[key] = obj
        self.last_access[key] = t
        self.last_access_inv[t] = key
        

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


def get_utm_zone(lat, lon):
    """A function to grab the UTM zone number for any lat/lon location"""
    zone_str = str(int((lon + 180) / 6) + 1)

    if (lat >= 56.0) & (lat < 64.0) & (lon >= 3.0) & (lon < 12.0):
        zone_str = '32'
    elif (lat >= 72.0) & (lat < 84.0):
        if (lon >= 0.0) & (lon < 9.0):
            zone_str = '31'
        elif (lon >= 9.0) & (lon < 21.0):
            zone_str = '33'
        elif (lon >= 21.0) & (lon < 33.0):
            zone_str = '35'
        elif (lon >= 33.0) & (lon < 42.0):
            zone_str = '37'

    return zone_str


def get_utm_epsg(lat, lon, utm_zone=None):
    """A function to combine the UTM zone number and the hemisphere into an EPSG code"""

    if utm_zone is None:
        utm_zone = get_utm_zone(lat, lon)

    if lat > 0:
        return f'EPSG:{str(326)+str(utm_zone)}'
    else:
        return f'EPSG:{str(327)+str(utm_zone)}'


def sample_in_geometry(
    geom: shapely.geometry,
    n_samples: int,
) -> List[Point]:
    """
    samples points within a shapely object

    args:
        geom: the shapely object
        n_samples: the number of samples

    returns:
        a list of n_samples shapely Points within geom
    """
    r = []

    # extent of the bounding box of the geometry
    rangex = geom.bounds[2] - geom.bounds[0]
    rangey = geom.bounds[3] - geom.bounds[1]
    p1 = Point(geom.bounds[:2])

    for _ in range(n_samples):
        # sample a point in the bounding box until it falls within the geometry
        while True:
            p = Point(
                np.r_[p1.coords][0] + np.random.random(size=2) * np.r_[rangex, rangey],
            )
            if geom.contains(p):
                break

        r.append(p)

    return r


def latlon2meters(lat, lon):
    # lat, lon to meters
    import math

    r_major = 6378137.000
    x = r_major * math.radians(lon)
    scale = x / lon
    y = (
        180.0
        / math.pi
        * math.log(
            math.tan(
                math.pi / 4.0 + lat * (math.pi / 180.0) / 2.0,
            ),
        )
        * scale
    )
    return (y, x)


def meters2latlon(my, mx):
    'Converts XY point from Spherical Mercator EPSG:900913 to lat/lon in WGS84 Datum'

    lon = (mx / (math.pi * 6378137)) * 180.0
    lat = (my / (math.pi * 6378137)) * 180.0

    lat = (
        180 / math.pi * (2 * math.atan(math.exp(lat * math.pi / 180.0)) - math.pi / 2.0)
    )
    return lat, lon


@dataclass
class GCPPath:
    full_path: str
    bucket_id: str
    file_name: str
    parent_path: Optional[str] = field(default=None)
    suffix: Optional[str] = field(default=None)

    def __init__(self, full_path):

        # trick to ensure the prefix is always there
        full_path = add_gcp_prefix(remove_gcp_prefix(full_path))

        self.full_path = full_path
        self.bucket_id = str(Path(full_path.split('gs://')[1]).parts[0])

        self.parent_path = str(
            Path(full_path.split(self.bucket_id)[1]).parent,
        )[1:]
        self.file_name = str(Path(full_path).name)
        self.suffix = self.file_name.split('.')[1]

    def get_files_in_parent_directory(self, **kwargs):
        # initialize client
        client = storage.Client(**kwargs)
        # get bucket
        bucket = client.get_bucket(self.bucket_id)
        # get blob

        blobs = bucket.list_blobs(prefix=self.parent_path)
        # check if it exists

        files = ['gs://' + str(Path(self.bucket_id).joinpath(x.name)) for x in blobs]
        return files

    def get_files_in_parent_directory_with_suffix(self, suffix: str, **kwargs):
        # initialize client
        client = storage.Client(**kwargs)
        # get bucket
        bucket = client.get_bucket(self.bucket_id)
        # get blob

        blobs = bucket.list_blobs(prefix=self.parent_path)
        # check if it exists
        files = [
            'gs://' + str(Path(self.bucket_id).joinpath(x.name))
            for x in blobs
            if str(Path(x.name).suffix) == suffix
        ]
        return files

    def get_files_in_parent_directory_with_name(
        self,
        name: Optional[str] = None,
        **kwargs,
    ):
        # initialize client
        client = storage.Client(**kwargs)
        # get bucket
        bucket = client.get_bucket(self.bucket_id)
        # get blob

        blobs = bucket.list_blobs(prefix=self.parent_path)

        if name is None:
            name = self.get_file_name_stem()
        # check if it exists
        files = [
            'gs://' + str(Path(self.bucket_id).joinpath(x.name))
            for x in blobs
            if name in str(Path(x.name))
        ]
        return files

    def get_file_name_stem(self):
        return str(Path(self.file_name).stem)

    def transfer_file_to_bucket(
        self,
        destination_bucket_name: str,
        destination_file_path: str,
        **kwargs,
    ):
        """Transfers using the google-storage package
        Args:
            destination_file_path (str): the destination to the file path
            name (bool): flag to check for the name or not
        Returns:
            None
        Examples:
            Example with no name attached
            >>> origin = 'gs://bucket/path/to/my/file.suffix'
            >>> my_path_class = GCPPath(origin)
            >>> dest = 'gs://newbucket/new/path/'
            >>> my_path_class.transfer_file_to_bucket(dest)
            Another example, except we have the name attached:
            >>> origin = 'gs://bucket/path/to/my/file.suffix'
            >>> my_path_class = GCPPath(origin)
            >>> dest = 'gs://newbucket/new/path/to/my/file.suffix'
            >>> my_path_class.transfer_file_to_bucket(dest, name=True)
        """

        storage_client = storage.Client(**kwargs)
        source_bucket = storage_client.get_bucket(self.bucket_id)
        source_blob = source_bucket.blob(self.get_file_path())

        destination_bucket = storage_client.get_bucket(destination_bucket_name)

        destination_blob_name = str(
            Path(destination_file_path).joinpath(self.file_name),
        )
        # copy to new destination
        source_bucket.copy_blob(
            source_blob,
            destination_bucket,
            destination_blob_name,
        )

        return self

    def transfer_file_to_bucket_gsutils(
        self,
        destination_file_path: str,
        file_name: bool = False,
        **kwargs,
    ):
        """Transfers using the gsutils package
        Very useful function when we have files that are quite large.
        The standard google-storage package doesn't work well with these
        types of files.
        Args:
            destination_file_path (str): the destination to the file path
        Returns:
            None
        Examples:
            Example with no name attached
            >>> origin = 'gs://bucket/path/to/my/file.suffix'
            >>> my_path_class = GCPPath(origin)
            >>> dest = 'gs://newbucket/new/path/'
            >>> my_path_class.transfer_file_to_bucket_gsutils(dest)
            Another example, except we have the name attached:
            >>> origin = 'gs://bucket/path/to/my/file.suffix'
            >>> my_path_class = GCPPath(origin)
            >>> dest = 'gs://newbucket/new/path/to/my/file.suffix'
            >>> my_path_class.transfer_file_to_bucket_gsutils(dest, name=True)
        """

        # remove prefix
        destination_file_path = remove_gcp_prefix(destination_file_path)
        # join paths
        if not file_name:
            destination_file_path = str(
                Path(destination_file_path).joinpath(self.file_name),
            )
        # add prefix
        destination_file_path = add_gcp_prefix(destination_file_path)

        subprocess.call(
            ['gsutil', 'cp', f'{self.full_path}', f'{destination_file_path}'],
        )

        return self

    def download_file_from_bucket(self, destination_path: str):

        client = storage.Client()

        bucket = client.get_bucket(self.bucket_id)
        # get blob
        blob = bucket.get_blob(self.get_file_path())

        # create directory if needed
        create_folder(destination_path)

        # get full path
        destination_file_name = Path(destination_path).joinpath(self.file_name)

        # download data
        blob.download_to_filename(str(destination_file_name))

        return destination_file_name

    def check_if_file_exists(self, **kwargs):
        # initialize client
        client = storage.Client(**kwargs)
        # get bucket
        bucket = client.get_bucket(self.bucket_id)
        # get blob
        blob = bucket.blob(self.get_file_path())
        # check if it exists
        return blob.exists()

    def delete(self, **kwargs):
        # initialize client
        client = storage.Client(**kwargs)
        # get bucket
        bucket = client.get_bucket(self.bucket_id)
        # get blob
        blob = bucket.blob(self.get_file_path())
        blob.delete()

    #         return get_files_in_bucket_directory(self.bucket_id, directory=self.parent_path, suffix=self.suffix)

    def get_file_path(self):
        return str(Path(self.parent_path).joinpath(self.file_name))

    def replace_bucket(self, bucket_id):
        self.bucket_id = bucket_id
        return self

    def replace_file_name(self, file_name):
        self.file_name = file_name
        return self

    def replace(self, original: str, replacement: str):

        full_path = self.full_path.replace(original, replacement)

        #         self.__init__(full_path)

        return GCPPath(full_path)


def download_data_from_bucket(
    filenames: List[str],
    destination_dir: str,
    # ml_split: str = "train",
    bucket_id: Optional[str] = None,
) -> None:
    """Function to download data from the bucket to a local destination directory.
    This function differs from the save_file_from_bucket() function in that
    it takes as input a list of filenames to be downloaded compared to save_file_from_bucket()
    which deals with only a single file.
    Wraps around the save_file_from_bucket() function to download the list of files.
    Args:
        filenames (List[str]): List of filenames to be downloaded from the bucket.
        destination_dir (str): Path of the destination directory.
        bucket_id (str, optional): Name of the bucket being used to download the files.
            Defaults to None.
    """

    for ifile in filenames:
        bucket_id = str(Path(ifile).parts[0])

        file_name = str(Path(*Path(ifile).parts[1:]))
        save_file_from_bucket(
            bucket_id,
            file_name=file_name,
            destination_file_path=destination_dir,
        )


def check_file_in_bucket_exists_gs(gs_path: str, **kwargs) -> bool:
    """
    Function to check if the file in the bucket exist utilizing Google Cloud Storage
    (GCP) blobs. Same as the check_file_in_bucket_exists() function but it takes as
    input the complete gcp gs path.
    Args:
      bucket_name (str): a string corresponding to the name of the GCP bucket.
      filename_full_path (str): a string containing the full path from bucket to file.
    Returns:
      A boolean value corresponding to the existence of the file in the bucket.
    """
    # initialize client
    client = storage.Client(**kwargs)

    # get bucket
    bucket_id = gs_path.split('gs://')[-1].split('/')[0]
    bucket = client.get_bucket(bucket_id)

    # get blob
    filename_full_path = gs_path.replace(f'gs://{bucket_id}/', '')
    blob = bucket.blob(filename_full_path)

    # check if it exists
    return blob.exists()


def check_file_in_bucket_exists(
    bucket_name: str,
    filename_full_path: str,
    **kwargs,
) -> bool:
    """
    Function to check if the file in the bucket exist utilizing Google Cloud Storage
    (GCP) blobs.
    Args:
      bucket_name (str): a string corresponding to the name of the GCP bucket.
      filename_full_path (str): a string containing the full path from bucket to file.
    Returns:
      A boolean value corresponding to the existence of the file in the bucket.
    """
    # initialize client
    client = storage.Client(**kwargs)
    # get bucket
    bucket = client.get_bucket(bucket_name)
    # get blob
    blob = bucket.blob(filename_full_path)
    # check if it exists
    return blob.exists()


def load_json_from_bucket(bucket_name: str, filename: str, **kwargs) -> Dict:
    """
    Function to load the json data for the WorldFloods bucket using the filename
    corresponding to the image file name. The filename corresponds to the full
    path following the bucket name through intermediate directories to the final
    json file name.
    Args:
      bucket_name (str): the name of the Google Cloud Storage (GCP) bucket.
      filename (str): the full path following the bucket_name to the json file.
    Returns:
      The unpacked json data formatted to a dictionary.
    """
    # initialize client
    client = storage.Client(**kwargs)
    # get bucket
    bucket = client.get_bucket(bucket_name)
    # get blob
    blob = bucket.blob(filename)
    # check if it exists
    # TODO: wrap this within a context
    return json.loads(blob.download_as_string(client=None))


# def generate_list_of_files(bucket_id: str, file_path: str):
#     """Generate a list of files within the mentioned filepath from the bucket."""

#     return None


def filter_land(gpddats: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Filter land from pandas dataframe (land class specified in hydrology maps from CopernicusEMS)"""
    isnot_land = gpddats.obj_type.apply(
        lambda g: g not in CLASS_LAND_COPERNICUSEMSHYDRO,
    )

    if np.sum(isnot_land) == gpddats.shape[0]:
        return gpddats

    gpddats_notland = gpddats[isnot_land].copy()
    if gpddats_notland.shape[0] == 0:
        return gpddats_notland

    land_geometries = gpddats.geometry[~isnot_land]
    land_geometries = cascaded_union(land_geometries.tolist())

    # Not all polygons are valid: filter to valid gpddats_notland
    gpddats_notland_valid = gpddats_notland[gpddats_notland['geometry'].is_valid]

    gpddats_notland_valid['geometry'] = gpddats_notland_valid.geometry.apply(
        lambda g: g.difference(land_geometries),
    )

    return gpddats_notland_valid


def filter_pols(gpddats: gpd.GeoDataFrame, pol_shapely: Polygon) -> gpd.GeoDataFrame:
    """filter pols that do not intersects pol_shapely"""
    gpddats_cp = gpddats[~(gpddats.geometry.isna() | gpddats.geometry.is_empty)].copy()

    return (
        gpddats_cp[
            gpddats_cp.geometry.apply(
                lambda g: g.intersects(pol_shapely),
            )
        ]
        .reset_index()
        .copy()
    )


def generate_list_of_files(bucket_id: str, file_path):
    """Generate a list of files from the bucket."""
    return None


def save_file_from_bucket(bucket_id: str, file_name: str, destination_file_path: str):
    """Function to save a file from a bucket to the mentioned destination file path.
    Args:
        bucket_id (str): the name of the bucket
        file_name (str): the name of the file in bucket (include the directory)
        destination_file_path (str): the directory of where you want to save the
            data locally (not including the filename)
    Returns:
        None: Returns nothing.
    Examples:
        >>> bucket_id = sample_bucket
        >>> file_name = 'path/to/file/and/file.csv'
        >>> dest = 'path/in/bucket/'
        >>> save_file_from_bucket(
        ...     bucket_id=bucket_id,
        ...     file_name=file_name,
        ...     destination_file_path=dest
        ... )
    """

    client = storage.Client()

    bucket = client.get_bucket(bucket_id)
    # get blob
    blob = bucket.get_blob(file_name)

    # create directory if needed
    create_folder(destination_file_path)

    # get full path
    destination_file_name = Path(destination_file_path).joinpath(
        file_name.split('/')[-1],
    )
    # download data
    blob.download_to_filename(str(destination_file_name))

    return None


def open_file_from_bucket(target_directory: str):
    """Function to open a file directly from the bucket.
    Args:
        target_directory (str): Complete filepath of the file to be opened
            within the session.
    Returns:
        google.cloud.storage.blob.Blob: Returns the blob of file
            that is read into memory within the current session.
    Example:
        >>> target_directory = 'path/to/file/and/file.pkl'
        >>> open_file_from_bucket(target_directory)
    """

    bucket_id, file_path, file_name = parse_gcp_path(target_directory)

    file_path = str(Path(file_path).joinpath(file_name))[1:]
    client = storage.Client()

    bucket = client.get_bucket(bucket_id)
    # get blob
    blob = bucket.get_blob(file_path)

    # download data
    blob = blob.download_as_string()

    return blob


def save_file_to_bucket(target_directory: str, source_directory: str):
    """Function to save file to a bucket.
    Args:
        target_directory (str): Destination file path.
        source_directory (str): Source file path
    Returns:
        None: Returns nothing.
    Examples:
        >>> target_directory = 'target/path/to/file/.pkl'
        >>> source_directory = 'source/path/to/file/.pkl'
        >>> save_file_to_bucket(target_directory)
    """

    client = storage.Client()

    bucket_id, _, _ = parse_gcp_path(target_directory)
    file_path = target_directory.split(bucket_id)[1][1:]

    bucket = client.get_bucket(bucket_id)

    # get blob
    blob = bucket.blob(file_path)

    # upload data
    blob.upload_from_filename(source_directory)

    return None


def check_path_exists(path: str) -> None:
    """Checks if the given exists.
    Args:
        path (str): Input file path
    Raises:
        ValueError: Raises an error in case the file path does not exist
    Returns:
        None: Returns nothing.
    """
    if not Path(path).is_dir():
        raise ValueError(f'Unrecognized path: {str(Path(path))}')
    return None


def create_folder(directory: str) -> None:
    """Function to create directory if it doesn't exist.
    Args:
        directory (str): directory to be created if it doesn't already exist.
    Example:
        Typical usage example:
        >>> from ml4floods.data.utils import create_folder
        >>> directory = "./temp"
        >>> create_folder(directory)
    """

    try:
        Path(directory).mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"Folder '{directory}' Is Already There.")
    else:
        print(f"Folder '{directory}' is created.")


def get_files_in_directory_gcp(bucket_id: str, directory: str, **kwargs) -> List[str]:
    """Function to return the list of files within a given directory.
    Args:
        directory (str): Directory path to get the file list from.
        suffix (str): file extension to be listed
    Returns:
        List[str]: Returns the list of files that match the given extension
            within the given directory.
    """
    client = storage.Client(**kwargs)
    # get bucket
    bucket = client.get_bucket(bucket_id)
    # get blob

    blobs = bucket.list_blobs(prefix=directory)
    # check if it exists

    # for
    files = [
        str(Path(bucket_id).joinpath(x.name))
        for x in blobs
        #     if str(Path(x.name).suffix) == suffix
    ]

    return files


def get_files_in_directory(directory: str, suffix: str) -> List[str]:
    """Function to return the list of files within a given directory.
    Args:
        directory (str): Directory path to get the file list from.
        suffix (str): file extension to be listed
    Returns:
        List[str]: Returns the list of files that match the given extension
            within the given directory.
    """
    p = Path(directory).glob(f'*{suffix}')
    files = [str(x) for x in p if x.is_file()]
    return files


# TODO: This is a redundant function.
# Refactor all the code to use only one of
# these two functions and get rid of the redundant function.
def get_filenames_in_directory(directory: str, suffix: str) -> List[str]:
    """Function to return the list of files within a given directory.
    Args:
        directory (str): Directory path to get the file list from.
        suffix (str): file extension to be listed
    Returns:
        List[str]: Returns the list of files that match the given extension
            within the given directory.
    """
    p = Path(directory).glob(f'*{suffix}')
    files = [str(x.name) for x in p if x.is_file()]
    return files


# def get_files_in_bucket_directory(
#     bucket_id: str, directory: str, suffix: str
# ) -> List[str]:
#     p = Path(directory).glob(f"*{suffix}")
#     files = [str(x) for x in p if x.is_file()]
#     return files


def get_files_in_bucket_directory_gs(
    gs_path: str,
    suffix: str = None,
    substring: str = None,
    **kwargs,
) -> List[str]:
    """Function to return a list of files in gcp bucket path.
    This function is different from the `get_files_in_bucket_directory()` function
    because this function takes the entire gcp path as input instead of components of the path.
    Args:
        gs_path (str): the entire file/directory path stored in the gcp bucket
        suffix (str): the filename suffix, e.g. '.tif'
    Returns:
        files (List[str]): a list of filenames with the fullpaths
    """

    # initialize client
    client = storage.Client(**kwargs)

    # get bucket
    bucket_id = gs_path.split('gs://')[-1].split('/')[0]
    bucket = client.get_bucket(bucket_id)

    # get blob
    directory = gs_path.replace(f'gs://{bucket_id}/', '')
    blobs = bucket.list_blobs(prefix=directory)

    # check if it exists
    files = [
        f'gs://{x.bucket.name}/{str(x.name)}'
        for x in blobs
        if ((suffix is None) or (str(Path(x.name).suffix) == suffix))
    ]
    if substring is not None:
        files = [f for f in files if substring in os.path.basename(f)]

    return files


def get_files_in_bucket_directory(
    bucket_id: str,
    directory: str,
    suffix: str = None,
    **kwargs,
) -> List[str]:
    """Function to return a list of files in bucket directory
    Args:
        bucket_id (str): the bucket name to query
        directory (str): the directory within the bucket to query
        suffix (str): the filename suffix, e.g. '.tif'
        full_path (bool): whether to add the full path to filenames or not
    Returns:
        files (List[str]): a list of filenames with the fullpaths
    """

    # initialize client
    client = storage.Client(**kwargs)
    # get bucket
    bucket = client.get_bucket(bucket_id)
    # get blob
    blobs = bucket.list_blobs(prefix=directory)
    # check if it exists

    files = [
        str(x.name)
        for x in blobs
        if ((suffix is None) or (str(Path(x.name).suffix) == suffix))
    ]
    return files


class CustomJSONEncoder(json.JSONEncoder):

    # TODO encode shapely.geometry objects
    # TODO encode timestamps with isoformat()
    def default(self, obj_to_encode):
        """Pandas and Numpy have some specific types that we want to ensure
        are coerced to Python types, for JSON generation purposes. This attempts
        to do so where applicable.
        """
        # Pandas dataframes have a to_json() method, so we'll check for that and
        # return it if so.
        if hasattr(obj_to_encode, 'to_json'):
            return obj_to_encode.to_json()
        # Numpy objects report themselves oddly in error logs, but this generic
        # type mostly captures what we're after.
        if isinstance(obj_to_encode, np.generic):
            return obj_to_encode.item()
        # ndarray -> list, pretty straightforward.
        if isinstance(obj_to_encode, np.ndarray):
            return obj_to_encode.tolist()
        # torch or tensorflow -> list, pretty straightforward.
        if hasattr(obj_to_encode, 'numpy'):
            return obj_to_encode.numpy().tolist()
        # If none of the above apply, we'll default back to the standard JSON encoding
        # routines and let it work normally.
        return super().default(obj_to_encode)


def parse_gcp_path(full_path: str) -> Tuple[str, str, str]:
    """Parse the bucket"""
    # parse the components
    bucket_id = str(Path(full_path.split('gs://')[1]).parts[0])
    file_path = str(Path(full_path.split(bucket_id)[1]).parent)
    file_name = str(Path(full_path).name)

    return bucket_id, file_path, file_name


def copy_file_between_gcpbuckets(
    source_bucket_name: str,
    source_file_path: str,
    destination_bucket_name: str,
    destination_blob_name: str,
    **kwargs,
) -> None:
    """
    Function for copying files between directories or buckets. it will use GCP's copy
    function.
    Args:
        source_bucket_name (str): name of SOURCE bucket
        source_file_path (str): name of SOURCE file path (without bucket name)
        destination_bucket_name (str): name of DESTINATION bucket
        destination_blob_name (str): name of DESTINATION file path (without bucket name)
    Examples:
        >>> source_bucket_name = "bucket_id_source"
        >>> destination_bucket_name = "destination_bucket_name"
        >>> file_path_from = "path/to/data.tif"
        >>> file_path_to = "path/to/data.tif"
        >>> mv_blob(source_bucket_name, file_path_from, destination_bucket_name, file_path_to)
    """
    storage_client = storage.Client(**kwargs)
    source_bucket = storage_client.get_bucket(source_bucket_name)
    source_blob = source_bucket.blob(source_file_path)
    destination_bucket = storage_client.get_bucket(destination_bucket_name)

    # copy to new destination
    source_bucket.copy_blob(
        source_blob,
        destination_bucket,
        destination_blob_name,
    )

    return None


def add_gcp_prefix(filepath: str, bucket_name: Optional[str] = None):
    """Adds the annoying GCP prefix!!!!!
    Args:
        filepath (str): the filepath within the bucket
        gcp_prefix (str): the bucketname
    Returns:
        filepath (str): with the gcp prefix
    Examples:
        >>> add_gcp_prefix("test", "bucket")
        gs://bucket/test
    """
    if bucket_name is not None:
        return 'gs://' + str(Path(bucket_name).joinpath(filepath))
    else:
        return 'gs://' + filepath


def remove_gcp_prefix(filepath: str, gcp_prefix: bool = False):
    """Adds the annoying GCP prefix!!!!!
    Args:
        filepath (str): the filepath within the bucket
        gcp_prefix (str): the bucketname
    Returns:
        filepath (str): with the gcp prefix
    Examples:
        >>> add_gcp_prefix("test", "bucket")
        gs://bucket/test
    """
    filepath = filepath.replace('gs://', '')
    if gcp_prefix:
        return str(Path(*Path(filepath).parts[1:]))
    else:
        return filepath


def write_geojson_to_gcp(gs_path: str, geojson_val: gpd.GeoDataFrame) -> None:
    """
    This function takes a GeoPandas DataFrame and writes it to the Google Cloud Storage bucket as a GeoJSON file.
    Args:
      bucket_id (str): the name of the Google Cloud Storage Bucket (GCP).
      file_directory_path_gcp (str): the name of the destination directory path in the GCP bucket.
      geojson_file_name (str): the name of the geojson file.
      floodmap (gpd.GeoDataFrame): the GeoPandas DataFrame containing the flood, area of interest,
        hydrography, and observed event polygons derived from Copernicus EMS.
    Returns:
      None
    """
    client = storage.Client()

    f = BytesIO()
    geojson_val.to_file(f, driver='GeoJSON')
    f.seek(0)

    bucket_id = gs_path.split('gs://')[-1].split('/')[0]
    bucket = client.get_bucket(bucket_id)

    filename_full_path = gs_path.replace(f'gs://{bucket_id}/', '')
    blob = bucket.blob(filename_full_path)

    blob.upload_from_file(f)


def write_pickle_to_gcp(gs_path: str, dict_val: dict) -> None:
    client = storage.Client()

    f = BytesIO()
    pickle.dump(dict_val, f)
    f.seek(0)

    bucket_id = gs_path.split('gs://')[-1].split('/')[0]
    bucket = client.get_bucket(bucket_id)

    filename_full_path = gs_path.replace(f'gs://{bucket_id}/', '')
    blob = bucket.blob(filename_full_path)

    blob.upload_from_file(f)


def read_pickle_from_gcp(gs_path) -> dict:
    from google.cloud import storage

    client = storage.Client()

    bucket_id = gs_path.split('gs://')[-1].split('/')[0]
    bucket = client.get_bucket(bucket_id)

    filename_full_path = gs_path.replace(f'gs://{bucket_id}/', '')
    blob = bucket.blob(filename_full_path)

    pickle_in = blob.download_as_string()
    my_dictionary = pickle.loads(pickle_in)

    return my_dictionary


def write_json_to_gcp(gs_path: str, dict_val: dict) -> None:
    client = storage.Client()
    bucket_id = gs_path.split('gs://')[-1].split('/')[0]
    bucket = client.get_bucket(bucket_id)

    filename_full_path = gs_path.replace(f'gs://{bucket_id}/', '')
    blob = bucket.blob(filename_full_path)

    with BytesIO() as f:
        f.write(json.dumps(dict_val, cls=CustomJSONEncoder).encode())
        f.seek(0)
        blob.upload_from_file(f)


def read_json_from_gcp(gs_path: str) -> Dict:
    client = storage.Client()

    bucket_id = gs_path.split('gs://')[-1].split('/')[0]
    bucket = client.get_bucket(bucket_id)

    filename_full_path = gs_path.replace(f'gs://{bucket_id}/', '')
    blob = bucket.blob(filename_full_path)
    json_string = blob.download_as_string()
    return json.loads(json_string)


def open_rasterio_multiple(
    paths: List[str],
    use_xarray: bool = True,
    time: bool = False,
    fill_value_default: Union[int, float] = 0.0,
    chunk_xy: int = 1024 * (2 ** 0),
) -> xarray.DataArray:
    """
    Open multiple files with xarray.open_rasterio.
    Args:
        paths: files to open.
        use_xarray: (default=True). Return a list of xarray.DataArray objects.
            Otherwise, a list of DatasetReader objects.
        time: If use_xarray==True, returns a single (T, C, H, W) load time-cube.
        chunk_xy: (default=1024*(2**4)).
            Chunk sizes along x and y dimensions. If chunks is provided,
            it is used to load each DataArray into a dask array.
        fill_value_default: value to fill areas out of the raster
    Returns:
        list of rasterio.DataReader or xarray.DataArray.
    """

    if chunk_xy is None:
        chunks = None
    else:
        chunks = {'x': chunk_xy, 'y': chunk_xy}

    xr_list = []
    for p in paths:
        # opening with xarray (xarray.open_rasterio) can't read from different processes
        # because rasterio.DatasetReader is not process safe.
        # See https://rasterio.readthedocs.io/en/latest/topics/concurrency.html
        X_iter = rioxarray.open_rasterio(
            p, parse_coordinates=True, chunks=chunks, cache=False, lock=False,
        )

        # Set manually the crs as in rasterio otherwise reproject fail for LIR rasters
        with rasterio.open(p) as src:
            X_iter.attrs['crs'] = src.crs

        xr_list.append(X_iter)

    if time:
        dates = xarray.Variable('time', range(len(xr_list)))
        X = xarray.concat(xr_list, dim=dates)
        # Bounds attribute - useful for finding overlaps
    else:
        X = xarray.concat(xr_list, dim='band')  # concat though band dimension

    X.attrs['bounds'], X.attrs['transform'] = coords_to_bounds_transform(X.coords)
    X.attrs['resolution'] = getresolution(X)
    X.attrs['fill_value_default'] = fill_value_default

    return X


def getresolution(data: xarray.DataArray) -> Tuple[float, float]:
    """Return absolution value of resolution in x and y axes"""
    resx = float(abs(data.coords['x'][1] - data.coords['x'][0]))
    resy = float(abs(data.coords['y'][1] - data.coords['y'][0]))
    return resx, resy


def coords_to_bounds_transform(
    coords: xarray.Coordinate,
) -> Tuple[Tuple[float, float, float, float], rasterio.Affine]:
    """
    Compute the bounds and the geotransform from the coordinates of a xarray.DataArray object.

    This function is an inverse of the coordinates computation that is in `xarray.open_rasterio`

    Args:
        coords: if `data` is an xarray.DataArray object data.coords has its coordinates

    Returns:
        Bounds and geotransform of the coordinates.
    """

    resx = float(abs(coords['x'][1] - coords['x'][0]))
    resy = float(abs(coords['y'][1] - coords['y'][0]))
    resx2 = resx / 2.0
    resy2 = resy / 2.0

    x_min = float(coords['x'][0] - resx2)
    x_max = float(coords['x'][-1] - resx2 + resx)  # why not + resx2
    y_max = float(coords['y'][0] + resy2)
    y_min = float(coords['y'][-1] + resy2 - resy)  # why not - resy2

    # We add in the y coordinate because images are referenced from top coordinate,
    # see xarray.open_rasterio
    bounds = (x_min, y_min, x_max, y_max)

    # Compute affine transform for a given bounding box and resolution.
    transform = rasterio.transform.from_origin(bounds[0], bounds[3], resx, resy)

    return bounds, transform
