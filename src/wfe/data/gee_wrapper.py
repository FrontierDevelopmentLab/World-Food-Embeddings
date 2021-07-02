import asyncio
import io
import json
import logging
from datetime import datetime
from datetime import timedelta
from typing import Iterable
from typing import Iterator
from typing import List
from typing import Tuple
from time import time

import logging
import hashlib, os, ee
import aiohttp
import ee
import numpy as np
from . import utils
from google.auth.transport.requests import AuthorizedSession

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def get(url, session, output):
    try:
        async with session.get(url=url) as response:
            if response.status == 200:
                resp = await response.read()
                with open(output, mode='wb') as f:
                    f.write(resp)

            print(
                f'Successfully got url {url} with resp of length {len(resp)}.',
            )
    except Exception as e:
        print(f'Unable to get url {url} due to {e.__class__}.')


def date_iterator(
    start_date: str,
    end_date: str,
    day_step: int,
    format: str = '%Y-%m-%d',
) -> Iterator[Tuple[str, str]]:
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

    async def download_urls(self, urls: Iterable[Tuple[str, str]]):
        async with aiohttp.ClientSession() as session:
            ret = await asyncio.gather(
                *(get(url[0], session, f'{url[1]}.zip') for url in urls),
            )
        print(f'Finalized all. Return is a list of len {len(ret)} outputs.')

    def export_img(
        self,
        img: ee.Image,
        coords: Tuple[float, float],
        dimensions: Tuple[int, int],
        description: str,
        bucket: str,
        filename: str,
    ) -> ee.batch.Task:
        """Create and start an Image task that is added to GEE batch processing.

        Args:
            img (ee.Image): an GEE Image, for example collection.mosaic()
            coords (Tuple[float, float]): Starting coords of the region to extract
            dimensions (Tuple[int, int]): Img dimensions in pixels, ex (256,256)
            description (str): A description for the task
            bucket (str): The bucket where to store the results
            filename (str): The output filename (without extension). Can be a path dir/filename

        Returns:
            ee.batch.Task: the resulting task. Check status with task.status()
        """
        proj = ee.Projection('EPSG:4326').atScale(10).getInfo()
        scale_y = -proj['transform'][0]
        scale_x = proj['transform'][4]

        logger.info('Creating new task...')
        task = ee.batch.Export.image.toCloudStorage(
            image=img,
            description=description,
            bucket=bucket,
            fileNamePrefix=filename,
            crs='EPSG:4326',
            crs_transform=[scale_x, 0, coords[0], 0, scale_y, coords[1]],
            dimensions=dimensions,
        )
        logger.info(f'Starting task {description}...')
        task.start()
        return task

    def export_mosaic(
        self,
        start_date: str,
        end_date: str,
        coords: Tuple[float, float],
        dimensions: Tuple[int, int],
        bands: List,
        bucket: str,
        dirname: str,
    ) -> ee.batch.Task:
        """Start a task to export a mosaic to a bucket

        Args:
            start_date (str): mosaic start date
            end_date (str): mosaic end date
            coords (Tuple[float, float]): Starting coords of the region to extract
            dimensions (Tuple[int, int]): Mosaic dimensions in pixels, ex (256,256)
            bands (List): Sen 2 bands to add.
            bucket (str): The bucket where to store the results
            dirname (str): The output dir in the bucket

        Returns:
            ee.batch.Task: the resulting task. Check status with task.status()
        """

        region = ee.Geometry.Point(coords)
        collection = ee.ImageCollection('COPERNICUS/S2')
        collection = collection.select(*bands)
        collection = collection.filterBounds(region)
        collection = collection.filterDate(start_date, end_date)
        collection = collection.mosaic()

        name = f'mosaic_{start_date}_{end_date}_{coords[0]}_{coords[1]}'
        name += f"_{dimensions[0]}x{dimensions[1]}_{''.join(bands)}"

        filename = f'{dirname}/mosaic/{dimensions[0]}x{dimensions[1]}/'
        filename += f"{coords[0]}_{coords[1]}/{start_date}_{end_date}_{''.join(bands)}"
        task = self.export_img(
            collection,
            coords,
            dimensions,
            name,
            bucket,
            filename,
        )
        return task

    def export_timeseries_mosaic(
        self,
        start_date: str,
        end_date: str,
        day_step: int,
        coords: Tuple[float, float],
        dimensions: Tuple[int, int],
        bands: List,
        bucket: str,
        dirname: str,
    ) -> List[ee.batch.Task]:
        """Export timeseries mosaics between given dates at a day_step intervals.
        For example if day_step is set to 10, it will mosaic images every 10 days
        having a 10 day timeseries from the same coord location.

        Args:
            start_date (str): the start date
            end_date (str): the end date
            day_step (int): day intervals to sample a new mosaic
            coords (Tuple[float, float]): The coordinates from where to get the mosaic timeseries
            dimensions (Tuple[int, int]): Resulting image dimensions (read GEE limitations on data transfer)
            bands (List, optional):  Sen 2 bands. Defaults to ['B4', 'B3', 'B2'].
            bucket (str): The bucket where to store the results
            dirname (str): The output dir in the bucket

        Returns:
            List[ee.batch.Task]: the resulting task. Check status with task.status()

        Example:
            tasks = gee_wrapper.export_timeseries_mosaic(
                '2019-06-01', '2019-08-01', 5,
                [-121.68626826832939,
                38.059141484827485],
                (64, 64), ["B4","B3","B2"],'a_bucket', 'a_dirname')
        """
        tasks = []
        for date_1, date_2 in date_iterator(start_date, end_date, day_step, '%Y-%m-%d'):
            logger.info(f'Exporting mosaic for coordinates {coords}')
            tasks.append(
                self.export_mosaic(
                    date_1,
                    date_2,
                    coords,
                    dimensions,
                    bands,
                    bucket,
                    dirname,
                ),
            )

        return tasks

    def get_mosaic_url(
        self,
        start_date: str,
        end_date: str,
        coords: Tuple[float, float],
        dimensions: Tuple[int, int],
        bands: List = ['B4', 'B3', 'B2'],
        file_per_band: bool = True,
    ) -> Tuple[str, str]:

        proj = ee.Projection('EPSG:4326').atScale(10).getInfo()
        scale_y = -proj['transform'][0]
        scale_x = proj['transform'][4]

        region = ee.Geometry.Point(coords)
        collection = ee.ImageCollection('COPERNICUS/S2')
        collection = collection.filterBounds(region)
        collection = collection.filterDate(start_date, end_date)
        collection = collection.mosaic()

        name = f'mosaic_{coords[0]}_{coords[1]}'
        url = collection.getDownloadUrl(
            {
                'name': name,
                'crs': 'EPSG:4326',
                'crs_transform': [scale_x, 0, coords[0], 0, scale_y, coords[1]],
                'dimensions': dimensions,
                'bands': bands,
                'filePerBand': file_per_band,
            },
        )
        return url, name

    def get_timeseries_mosaic_urls(
        self,
        start_date: str,
        end_date: str,
        day_step: int,
        coords: Tuple[float, float],
        dimensions: Tuple[int, int],
        bands: List = ['B4', 'B3', 'B2'],
        file_per_band: bool = True,
    ) -> Iterable[Tuple[str, str]]:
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
            str: Mosaic timeseries download URL
        """
        res = []
        for date_1, date_2 in date_iterator(start_date, end_date, day_step, '%Y-%m-%d'):
            try:
                logger.info(f'Getting mosaic URL for coordinates {coords}')
                res.append(
                    self.get_mosaic_url(
                        date_1,
                        date_2,
                        coords,
                        dimensions,
                        bands,
                        file_per_band,
                    ),
                )
            except Exception as e:
                logger.error(f'Faile to get mosaic for {coords} with exception {e}')
                continue
        return res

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
        self,
        start_date: str,
        end_date: str,
        day_step: int,
        coords: Tuple[float, float],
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
            try:
                logger.info(f'Getting mosaic for coordinates {coords}')
                res.append(self.mosaic(date_1, date_2, coords, dimensions, bands))
            except Exception as e:
                logger.error(f'Faile to get mosaic for {coords} with exception {e}')
                continue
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