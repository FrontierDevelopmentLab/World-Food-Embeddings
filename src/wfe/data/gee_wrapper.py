import io
import json
from typing import List
from typing import Tuple

import ee
import numpy as np
from google.auth.transport.requests import AuthorizedSession


class GEEWrapper:
    def __init__(self, credentials, gcp_project):
        ee.Initialize(credentials)
        self._session = AuthorizedSession(credentials)
        self._project = gcp_project

    def _compute_expression(
        self,
        serialized_expression: str,
        coords: Tuple[float, float],
        dimensions: Tuple[int, int],
        bands: List = ['B4', 'B3', 'B2'],
    ) -> np.ndarray:
        """Perform a computation given by the ImageCollection serialized expression

        Args:
            serialized_expression (str): Serialized gee expression
                            Example:
                            collection = ee.ImageCollection('COPERNICUS/S2')
                            collection = collection.filterBounds(region)
                            serialized_expression = ee.serializer.encode(collection.mosaic())

            bands (List): Sen 2 Bands, default to B4, B3, B2
            dimensions (Tuple[int, int]): Resulting image dimensions (width, height)
            coords (Tuple[int, int]): Coordinates where to apply the computation
        """
        url = (
            'https://earthengine.googleapis.com/v1beta/projects/{}/image:computePixels'
        )
        url = url.format(self._project)

        # Get scales out of the transform.
        proj = ee.Projection('EPSG:4326').atScale(10).getInfo()
        scale_y = -proj['transform'][0]
        scale_x = proj['transform'][4]

        response = self._session.post(
            url=url,
            data=json.dumps(
                {
                    'expression': serialized_expression,
                    'fileFormat': 'NPY',
                    'bandIds': bands,
                    'grid': {
                        'dimensions': {
                            'width': dimensions[0],
                            'height': dimensions[1],
                        },
                        'affineTransform': {
                            'scaleX': scale_x,
                            'shearX': 0,
                            'translateX': coords[0],
                            'shearY': 0,
                            'scaleY': scale_y,
                            'translateY': coords[1],
                        },
                        'crsCode': 'EPSG:4326',
                    },
                },
            ),
        )

        image_content = response.content
        arr = np.load(io.BytesIO(image_content))
        arr = np.dstack([arr[el] for el in arr.dtype.names]).astype(np.int16)
        return arr

    def mosaic(
        self,
        start_date: str,
        end_date: str,
        coords: Tuple[float, float],
        dimensions: Tuple[int, int],
        bands: List = ['B4', 'B3', 'B2'],
    ):
        """Get an image constructed by a mosaic that compose satellite
            images between the given dates

        Args:
            start_date (str): start date in %Y-%m-%d format
            end_date (str): end date in in %Y-%m-%d format
            coords (Tuple[float, float]): The coordinates from where to get the mosaic
            dimensions (Tuple[int, int]): Resulting image dimensions (read GEE limitations on data transfer)
            bands (List, optional): Sen 2 bands. Defaults to ['B4', 'B3', 'B2'].

        Returns:
            [type]: [description]
        """
        region = ee.Geometry.Point(coords)
        collection = ee.ImageCollection('COPERNICUS/S2')
        collection = collection.filterBounds(region)
        collection = collection.filterDate(start_date, end_date)
        serialized = ee.serializer.encode(collection.mosaic())
        return self._compute_expression(serialized, coords, dimensions, bands)
