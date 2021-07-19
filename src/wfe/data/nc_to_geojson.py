import json
import pathlib
from datetime import datetime
from pathlib import Path

import geojson
import numpy as np
import rasterio
from rasterio.features import shapes
from skimage.measure import block_reduce


def landcover_netcdf_to_geojson(
    output_path: pathlib.Path,
    path_nc_file: str,
    debug: bool = False,
):
    """netcdf to geojson conversion of landcover data

    Args:
        output_path (pathlib.Path): path for the geojson output
        path_nc_file (str): netcdf location as string
        debug (bool, optional): Debug Fraction of the dataset. Defaults to False.
    """
    with rasterio.open('netcdf:' + path_nc_file + ':lccs_class') as src:

        image = src.read(1).astype(np.uint8)

        print(image.shape)

        # debug case for faster computation
        if debug:
            image = image[:500, :500]
        print(f'image shape is: \n {image.shape}')

        # Matrix describing affine transformation of the plane.
        orig_affine_transform = src.transform
        affine_list = []
        for i in orig_affine_transform:
            affine_list.append(i)
        affine_list[0] = affine_list[0] * 10
        affine_list[4] = affine_list[4] * 10
        # affine list from 3D to 2D - using only the first 6 values:
        affine_list_2D = affine_list[:6]

        print(f'affine list is:  {affine_list} \n')
        print(f'affine list type is:  {type(affine_list)} \n')
        print(f'rasterio version is:  {rasterio.__version__} \n')

    print('creating mask ...')

    # select relevant values with crop information
    crop_classes = [10, 11, 12, 20, 30]
    mask = np.isin(image, crop_classes).astype(np.uint8)
    mask_reduced = block_reduce(mask, block_size=(10, 10), func=np.sum)

    mask = mask_reduced.astype(np.uint8)
    print(mask.shape)
    print(np.unique(mask, return_counts=True))

    # save some memory
    del image

    fts = []
    for ii, (s, v) in enumerate(
        shapes((mask > 10).astype(np.uint8), mask=mask > 10, transform=affine_list_2D),
    ):  # noqa
        fts.append(
            geojson.Feature(
                properties={'raster_val': v},
                geometry=s,
            ),
        )

    output_filename = (
        'landcover_crop_2020' + datetime.now().strftime('%m%d-%H%M') + '.geojson'
    )

    json.dump(
        geojson.FeatureCollection(
            fts,
        ),
        open(output_path / output_filename, 'w'),
    )  # noqa


if __name__ == '__main__':
    landcover_netcdf_to_geojson(
        output_path=Path('/home/jupyter/DATA/data_preprocessed'),
        path_nc_file='/home/jupyter/DATA/data_raw/C3S-LC-L4-LCCS-Map-300m-P1Y-2020-v2.1.1.nc',  # noqa
        debug=False,
    )
