import io
import json
from datetime import datetime
from datetime import timedelta
from typing import Iterator
from typing import List
from typing import Tuple
from time import time

import logging
import hashlib, os, ee
import numpy as np
from . import utils
from google.auth.transport.requests import AuthorizedSession

logging.basicConfig(level=logging.INFO)

def date_iterator(start_date: str, end_date: str, day_step: int, format: str = '%Y-%m-%d') -> Iterator[Tuple[str, str]]:
    """Iterates between a start and end dates by a given step.

    Args:
        start_date (str): start date
        end_date (str): end date
        day_step (int): how many days between each step
        format (str, optional): date format. Defaults to '%Y-%m-%d'.

    Yields:
        Iterator[Tuple[str, str]]: an iterator where each element is date range in str format
    """
    start = datetime.strptime(start_date, format)
    end = datetime.strptime(end_date, format)
    current_start = start
    for n in range(day_step, int((end - start).days), day_step):
        current_end = start + timedelta(n)
        yield current_start.strftime(format), current_end.strftime(format)
        current_start = current_end


class GEEWrapper:
    def __init__(self, credentials, gcp_project, verbose=False):
        ee.Initialize(credentials)
        self._session = AuthorizedSession(credentials)
        self._project = gcp_project
        self.logger = logging.getLogger('GEEWrapper')
        self.verbose = verbose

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
        try:
            image_content = response.content
            arr = np.load(io.BytesIO(image_content))
            arr = np.dstack([arr[el] for el in arr.dtype.names]).astype(np.int16)
            return arr
        except Exception as e:
            print(f'{image_content} with error {e}')

    def mosaic(
        self,
        start_date: str,
        end_date: str,
        coords: Tuple[float, float],
        dimensions: Tuple[int, int],
        bands: List = ['B4', 'B3', 'B2'],
    ) -> np.ndarray:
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
        if self.verbose:
            self.logger.info(f"retrieving {start_date} - {end_date}")

        region = ee.Geometry.Point(coords)
        collection = ee.ImageCollection('COPERNICUS/S2')
        collection = collection.filterBounds(region)
        collection = collection.filterDate(start_date, end_date)
        serialized = ee.serializer.encode(collection.mosaic())
        return self._compute_expression(serialized, coords, dimensions, bands)

    def timeseries_mosaic(
        self, start_date: str, end_date: str, day_step: int, coords: Tuple[float, float],
        dimensions: Tuple[int, int],
        bands: List = ['B4', 'B3', 'B2'],
    ) -> np.ndarray:
        """Get mosaic timeseries between given dates at a day_step intervals.
        For example if day_step is set to 10, it will mosaic images every 10 days
        having a 10 day timeseries from the same coord location.

        Args:
            start_date (str): the start date
            end_date (str): the end date
            day_step (int): day intervals to sample a new mosaic
            coords (Tuple[float, float]): The coordinates from where to get the mosaic timeseries
            dimensions (Tuple[int, int]): Resulting image dimensions (read GEE limitations on data transfer)
            bands (List, optional):  Sen 2 bands. Defaults to ['B4', 'B3', 'B2'].

        Returns:
            np.ndarray: Mosaic timeseries
        """
        res = []
        for date_1, date_2 in date_iterator(start_date, end_date, day_step, '%Y-%m-%d'):  
            res.append(self.mosaic(date_1, date_2, coords, dimensions, bands))
        return np.array(res)


    def timeseries_mosaic_to_gcp_bucket(
            self, start_date: str, end_date: str, day_step: int, coords: Tuple[float, float],
            dimensions: Tuple[int, int],
            gcp_destination_path: str,
            bands: List = ['B4', 'B3', 'B2'],
        ):
        """Get mosaic timeseries between given dates at a day_step intervals.
        For example if day_step is set to 10, it will mosaic images every 10 days
        having a 10 day timeseries from the same coord location.

        Args:
            start_date (str): the start date
            end_date (str): the end date
            day_step (int): day intervals to sample a new mosaic
            coords (Tuple[float, float]): The coordinates from where to get the mosaic timeseries
            dimensions (Tuple[int, int]): Resulting image dimensions (read GEE limitations on data transfer)
            bands (List, optional):  Sen 2 bands. Defaults to ['B4', 'B3', 'B2'].
            gcp_destination_path (str): gcp path (bucket + folder path)  
        """

        time_start = time()

        # get timeseries
        arr = self.timeseries_mosaic(start_date = start_date, 
                                     end_date   = end_date,
                                     coords     = coords,
                                     day_step   = day_step,
                                     bands      = bands, 
                                     dimensions = dimensions)

        # save file and json metadata to local
        hname = hashlib.sha224(f"{start_date}_{end_date}_{str(coords)}_{day_step}_{str(bands)}_{str(dimensions)}".encode()).hexdigest()

        if self.verbose:
            self.logger.info(f'saving to {gcp_destination_path}/{hname}[.json|.npy]')
        
        hconfig = {
                    'name': hname,
                    'start_date': start_date, 
                    'end_date': end_date,
                    'coords': coords,
                    'day_step': day_step,
                    'bands': bands,
                    'dimensions': dimensions
                  }

        json_fname = f'{hname}.json'
        content_fname = f'{hname}.npy'

        with open(json_fname, 'w') as f:
            json.dump(hconfig, f)

        np.save(content_fname, arr)

        # upload to gcp
        try:
            utils.save_file_to_bucket(target_directory = f'{gcp_destination_path}/{json_fname}',
                                    source_directory = json_fname)

            utils.save_file_to_bucket(target_directory = f'{gcp_destination_path}/{content_fname}',
                                    source_directory = content_fname)
            
            os.remove(json_fname)
            os.remove(content_fname)
            
            elapsed = int(time() - time_start)

            if self.verbose:
                self.logger.info(f'elapsed time: {elapsed} secs')

        except Exception as e:
            
            os.remove(json_fname)
            os.remove(content_fname)
            raise e