import json
import pathlib
from tqdm import tqdm
import pandas as pd
import geopandas as gpd
import numpy as np
import rasterio as rio

import zarr
from gcsfs import GCSMap
from numpy.core.records import array
from rasterio.features import rasterize
from shapely import geometry


# from lucas ipynb:
def tile2annotation(tile, select_polygons, column_name, scale):
    '''fct from lucas ipynb'''

    select_polygons = select_polygons.to_crs(tile['utm_epsg'])

    arr_size = (int((tile['utm_geom'].bounds[2]-tile['utm_geom'].bounds[0])//scale),  # noqa
                int((tile['utm_geom'].bounds[3] -
                    tile['utm_geom'].bounds[1])//scale)
                )

    annotations = np.zeros(arr_size, dtype=np.uint8)

    affine = rio.transform.from_bounds(
        *tile['utm_geom'].bounds, arr_size[0], arr_size[1])

    # an iterable of (geometry, value) pairs
    rasterize(select_polygons[['geometry', column_name]].values.tolist(),
              fill=0,
              out=annotations,
              transform=affine,
              )

    return annotations


def array_to_bucket(
        patch_array: array,
        patch_id: int,
        bucket_ds_path: pathlib.Path,
        patch_size_m: int,
        chunk_size_m: int,
        scale: int,
):

    group = zarr.open(GCSMap(bucket_ds_path))

    z = group.create(
        patch_id,
        shape=(patch_size_m//scale, patch_size_m//scale),
        chunks=(chunk_size_m//scale, chunk_size_m//scale),
        dtype=np.uint16,
        overwrite=True
    )
    # write the array to zarr group
    z[:] = patch_array


def map_code_to_int(label_polygons):
    """maps landuse codes in label column to class

    Args:
        label_polygons: geodataframe

    Returns:
        label_polygons: geodataframe with correct labels
    """
    codes = pd.read_excel(
        '/home/jupyter/World-Food-Embeddings/DATA/CROME_LUCODE_LOOKUP.XLSX')
    code_dict = {code: int(val)+1 for code, val in codes.reset_index()
                 [['LUCODE', 'index']].values.tolist()}
    codes.reset_index()[['LUCODE', 'index']].values.tolist()
    code_dict['no_data'] = 0
    label_polygons['lucode_int'] = label_polygons['lucode'].map(code_dict)

    return label_polygons


def array_from_gpkg(
    label_polygons: str,
    bucket_ds_path: str,
    region_patches_gdf: str,
    column_name: str,
    chunk_size_m: int,
    patch_size_m: int,
    correct_crs: bool = False,
    scale: int = 10,
    map_codes=True,

):
    """create label array from polygon gpkg file, patch it and upload to bucket

    Args:
        label_polygons (str): gpkg containing labels
        bucket_ds_path (str): gcp bucket path
        column_name (str): column in the gdf that contains labels
        chunk_size_m (int): chunk size for zarr array
        patch_size_m (int, optional):  Defaults to 1000.
        correct_crs (bool, optional): Defaults to False.
        scale (int, optional): in m. Defaults to 10.
    """

    # get [patch_id] from bucket
    region_patches_gdf = gpd.read_file(
        region_patches_gdf).set_index("patch_id")

    # polygon back from string
    region_patches_gdf['utm_geom'] = region_patches_gdf['utm_geom'].apply(
        lambda r: geometry.shape(json.loads(r)))

    # read the labels gpkg
    label_df = gpd.read_file(label_polygons)
    if correct_crs:
        label_df = label_df.set_crs('EPSG:27700', allow_override=True)
        label_df = label_df.to_crs('EPSG:4326')
    if map_codes:
        label_df = map_code_to_int(label_df)
    # region_patches_gdf = region_patches_gdf[region_patches_gdf.geometry.intersects(  # noqa
    #     label_df.geometry.unary_union)]
    empty_idx_list = []
    for idx, tile in tqdm(region_patches_gdf.iterrows(), total=region_patches_gdf.shape[0]):  # noqa

        # filtering for polygons we want to use:
        polygons_within_patch = label_df.loc[label_df.intersects(
            tile['geometry'])].copy()
        # conversion from utm to wgs

        if len(polygons_within_patch) > 0:
            # create annotation array for each patch
            ann = tile2annotation(
                tile, polygons_within_patch, column_name, scale)
        else:
            ann = np.zeros((int(patch_size_m//scale),
                           int(patch_size_m//scale)))
            empty_idx_list.append(idx)

        array_to_bucket(
            ann,
            idx,
            bucket_ds_path,
            patch_size_m,
            chunk_size_m,
            scale,
        )

    if len(empty_idx_list)>0:
        fname = 'list_idx_empty.json'
        print (f"zero array stored as no label geometries found for {len(empty_idx_list)} chips, see list in local file '{fname}'")
        # save empty arrays to json
        json.dump(empty_idx_list, open(fname, 'w'))  # noqa


if __name__ == "__main__":

    array_from_gpkg(
        label_polygons="/home/jupyter/World-Food-Embeddings/DATA/Crop_Map_of_England_2020_Rutland.gpkg",  # noqa
        bucket_ds_path="fdl2021-wfe-data-dev/datasets/test_label_zarr",
        region_patches_gdf='/home/jupyter/World-Food-Embeddings/DATA/region_patches.gpkg',  # noqa
        column_name="lucode_int",
        chunk_size_m=10000,
        patch_size_m=10000,
        correct_crs=True,
        scale=10,
        map_codes=True,
    )
