import asyncio
import hashlib
import json
from datetime import datetime

import aiohttp
import geopandas as gpd
import google.auth.transport.requests
import google.oauth2.id_token
import numpy as np
import pandas as pd
import pkg_resources
from google.cloud import bigquery
from shapely.geometry import Point
from wfe.data import tiler
from wfe.data import utils


def get_s2tiles(s2_path=None):
    if s2_path is None:
        stream = pkg_resources.resource_stream(__name__, 'resources/S2_tiles.gpkg')
        return gpd.read_file(stream)
    else:
        return gpd.read_file(s2_path)


class S2Tiles:
    def __init__(self, s2tiles=None):
        """
        tile: a record from S2tiles.gpkg
        """
        try:
            if s2tiles is None:
                self.s2tiles = self.__class__.s2tiles
            else:
                self.s2tiles = s2tiles
        except Exception:
            print('loading Sentinel 2 tiles geometries')
            stream = pkg_resources.resource_stream(__name__, 'resources/S2_tiles.gpkg')
            self.__class__.s2tiles = gpd.read_file(stream)
            self.s2tiles = self.__class__.s2tiles

    def get_tiles(self, xlat, xlon):
        r = self.s2tiles[
            [i.contains(Point([xlon, xlat])) for i in self.s2tiles.geometry.values]
        ]
        return r


def divide_chunks(l, n):

    # looping till length l
    for i in range(0, len(l), n):
        yield l[i: i + n]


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


class S2CloudExtractorTask:
    def __init__(self, mgrs_tile, task_type, task_id=None, **kwargs):
        assert task_type in ['create', 'extract'], f"invalid task type '{task_type}'"

        self.mgrs_tile = mgrs_tile
        self.task_id = task_id
        self.task_type = task_type

        self.values = kwargs

    def __setitem__(self, key, value):
        self.values[key] = value
        return self

    def __getitem__(self, key):
        if key not in self.values:
            return ''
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
            'PARAMS',
            'STATUS',
            'ELAPSED_TIME_READING',
            'ELAPSED_TIME_WRITING',
            'ELAPSED_TIME_EXTRACTING',
        ]

        assert (
            msg_type in msg_types
        ), f"msg_type '{msg_type}' not allowed. msg_type must be in '{msg_types}' "

        if 'bqclient' not in dir(self):
            self.bqclient = bigquery.Client()

        vals = {
            'task_id': self.task_id,
            'mgrs_tile': self.mgrs_tile,
            'dataset': self.dataset_name,
            'task_type': self.get_type(),
            'msg_type': msg_type,
            'msg_payload': msg_payload,
            'timestamp': datetime.now().strftime('%Y-%m-%dT%H:%M:%S.%f'),
        }

        errors = self.bqclient.insert_rows_json(table_name, [vals])
        if errors != []:
            print(errors)
            raise ValueError(f'there where {len(errors)} error when inserting')

    def __repr__(self):
        if self.task_type == 'create':
            return (
                f"{self['storage_gs_path']}:{self.task_id} {self.mgrs_tile}"
                f" [{len(self['patches_coords'])} patches], with {len(self['sensing_times_list'])} time steps"
            )

        else:
            return (
                f"{self['storage_gs_path']}:{self.task_id} {self.mgrs_tile} {self['sensing_time']} "
                "[{len(self['patches_coords'])} patches] [{self['band']}]"
            )


class S2CloudExtractorClient:
    def __init__(
        self,
        storage_gs_path,
        region_to_patch,
        start_date,
        end_date,
        patch_size_m,
        bands,
        filters=[],
        chunk_size_m=None,
        product='L1',
    ):

        assert product in ['L1', 'L2'], 'wrong product name'

        self.region_to_patch = region_to_patch
        self.start_date = start_date
        self.end_date = end_date
        self.patch_size_m = patch_size_m
        self.bigq_client = bigquery.Client()
        self.bands = bands
        self.storage_gs_path = storage_gs_path

        self.tile_index_table = 'fdl-europe-world-food.SENTINEL_2.L2_INDEX'
        self.task_tracking_table = (
            'fdl-europe-world-food.SENTINEL_2.cloud_extractor_task_tracking'
        )

        if product == 'L1':
            self.tile_index_table = (
                'bigquery-public-data.cloud_storage_geo_index.sentinel_2_index'
            )

        if chunk_size_m is None:
            print('setting chunk_size_m equal to patch_size_m')
            self.chunk_size_m = patch_size_m
        else:
            self.chunk_size_m = chunk_size_m

        if self.patch_size_m % self.chunk_size_m != 0:
            raise ValueError(
                f'{self.patch_size_m} must be a multiple of {self.chunk_size_m}',
            )

        self.job_id = hashlib.sha224(
            (str(datetime.today()) + self.storage_gs_path).encode(),
        ).hexdigest()[:10]
        self.filters = filters

    def save_config(self):
        config = {
            'storage_gs_path': self.storage_gs_path,
            'start_date': self.start_date,
            'end_date': self.end_date,
            'patch_size_m': self.patch_size_m,
            'chunk_size_m': self.chunk_size_m,
            'bands': self.bands,
            'tile_index_table': self.tile_index_table,
            'task_tracking_table': self.task_tracking_table,
            'filters': self.filters,
        }

        fname = 'job_config.json'
        with open(fname, 'w') as f:
            json.dump(config, f)

        print(f'saving to {self.storage_gs_path}/{fname}')
        utils.save_file_to_bucket(f'{self.storage_gs_path}/{fname}', fname)

    def get_observations(self, tiles):
        # observations in those tiles in that time range

        # tiles: a dataframe with columns 'mgrs_tile' and 'geometry'
        tile_list = (
            '(' + ', '.join([f"'{i}'" for i in np.unique(tiles.mgrs_tile.values)]) + ')'
        )
        q = f"""SELECT * FROM `{self.tile_index_table}`
                WHERE mgrs_tile IN {tile_list}
                AND sensing_time>='{self.start_date}'
                AND sensing_time<='{self.end_date}'
                """
        query_job = self.bigq_client.query(q)  # API request
        obs = query_job.result().to_dataframe()  # Waits for query to finish
        obs = obs[['mgrs_tile', 'base_url', 'sensing_time']].merge(
            tiles, on='mgrs_tile',
        )
        return obs

    def job_status(self, what):
        assert what in ['create', 'extract']
        job_id = self.job_id + ('.E' if what == 'extract' else '.C')
        q = f"""SELECT * FROM `{self.task_tracking_table}`
                WHERE job_id = '{job_id}'
                """
        query_job = self.bigq_client.query(q)  # API request
        status = query_job.result().to_dataframe()  # Waits for query to finish
        return status

    def create_region_patches(self):
        self.region_patches = tiler.shp_to_utm_tiles(
            shp=self.region_to_patch,
            patch_size_m=self.patch_size_m,
            s2_path=S2Tiles.s2tiles,
        )
        self.region_patches['patch_id'] = self.region_patches.index
        self.region_patches.index = range(len(self.region_patches.index))
        print(f'there are {len(self.region_patches)} patches in the selected region  ')

        fname = 'region_patches.gpkg'
        print(f'saving to {self.storage_gs_path}/{fname}')
        self.region_patches.to_file(fname, driver='GPKG')
        utils.save_file_to_bucket(f'{self.storage_gs_path}/{fname}', fname)

        # save also the job config at this point
        self.save_config()

    def create_patch_specs(self):

        print(f'generating patches from {self.start_date} to {self.end_date}')

        # get the nw corner of each patch
        print('getting the corners of each patch', flush=True)
        tiles_with_coords = pd.merge(
            self.region_patches,
            S2Tiles.s2tiles[['Name', 'geometry']].rename(
                columns={'geometry': 'mgrs_tile_geometry'},
            ),
            how='left',
            left_on='tile_name',
            right_on='Name',
        ).rename(columns={'tile_name': 'mgrs_tile'})

        tiles_with_coords['lon'] = [i['coordinates'][0] for i in tiles_with_coords.nwp]
        tiles_with_coords['lat'] = [i['coordinates'][1] for i in tiles_with_coords.nwp]

        # mgrs_tile_geometry -> latlon
        tiles_with_coords = tiles_with_coords[
            [
                'patch_id',
                'mgrs_tile',
                'mgrs_tile_geometry',
                'lon',
                'lat',
                'pixel_offset_x',
                'pixel_offset_y',
            ]
        ]

        # get the observations
        print(
            's2 tiles for extraction',
            list(np.unique(tiles_with_coords.mgrs_tile)),
            flush=True,
        )
        obs = self.get_observations(tiles_with_coords)

        base_urls = np.unique(obs.base_url)
        print(
            f'will extract {len(obs)*len(self.bands)} observations in {len(base_urls)} patches x dates x bands',
            flush=True,
        )

        self.observed_patches = obs
        # make sure dates are treated as strings with ms accuracy for easy comparison later on
        self.observed_patches['sensing_time'] = (
            self.observed_patches['sensing_time'].astype(str).str[:23]
        )

        # store observations in dataset
        dobs = self.region_patches.merge(
            self.observed_patches[['patch_id', 'sensing_time', 'base_url']],
            on='patch_id',
        )
        fname = 'patches_observed.gpkg'
        print(f'saving to {self.storage_gs_path}/{fname}')
        dobs.to_file(fname, driver='GPKG')
        utils.save_file_to_bucket(f'{self.storage_gs_path}/{fname}', fname)

    def create_patch_tasks(self, max_patches_per_task=None):
        """
        creates one task per geographical patch, including several dates per patch
        """
        self.init_tasks = []
        print('creating patch tasks', flush=True)
        task_id = 1
        for mgrs_tile, patches in self.observed_patches.groupby(['mgrs_tile']):

            mgrs_tile_geometry = list(
                patches.mgrs_tile_geometry.values[0].boundary.coords,
            )

            patch_ids = np.unique(patches.patch_id.values)
            max_patches_in_this_baseurl = (
                len(patch_ids)
                if max_patches_per_task is None
                else max_patches_per_task
            )
            for patch_ids_chunk in divide_chunks(
                patch_ids, max_patches_in_this_baseurl,
            ):

                self.init_tasks.append(
                    S2CloudExtractorTask(
                        task_type='create',
                        storage_gs_path=self.storage_gs_path,
                        mgrs_tile=mgrs_tile,
                        sensing_times=sorted(
                            list(np.unique(patches.sensing_time.values)),
                        ),
                        patch_ids=list(patch_ids_chunk),
                        mgrs_tile_geometry=mgrs_tile_geometry,
                        patch_size_m=self.patch_size_m,
                        task_tracking_table=self.task_tracking_table,
                        job_id=self.job_id + '.C',
                        filters=[i.to_json() for i in self.filters],
                        bands_len=len(self.bands),
                        chunk_size_m=self.chunk_size_m,
                    ),
                )

        for task_id, task in enumerate(self.init_tasks):
            id_format = f'I{{{task_id+1}:0{len(str(len(self.init_tasks)))}d}}'
            task.task_id = eval("f'%s'" % id_format)

        print(f'created {len(self.init_tasks)} patch initialization tasks')

    def create_patch_observation_tasks(self, max_patches_per_task=None):
        """
        creates one task per geographical path and per observation of that task
        """
        self.extraction_tasks = []
        print('creating patch observations tasks', flush=True)

        # get the available sensing times per mgrs_tile
        sensing_times_per_mgrs_tile = {
            mgrs_tile: sorted(list(np.unique(patches.sensing_time.values)))
            for mgrs_tile, patches in self.observed_patches.groupby(['mgrs_tile'])
        }

        for (mgrs_tile, sensing_time), patches in self.observed_patches.groupby(
            ['mgrs_tile', 'sensing_time'],
        ):

            assert (
                len(np.unique(patches.mgrs_tile)) == 1
            ), 'a base_url must cover only one tile'

            base_url = patches.base_url.values[0]
            mgrs_tile_geometry = list(
                patches.mgrs_tile_geometry.values[0].boundary.coords,
            )
            patches_xy_offsets = [
                [i.patch_id, [i.pixel_offset_x, i.pixel_offset_y]]
                for _, i in patches.iterrows()
            ]
            max_patches_in_this_baseurl = (
                len(
                    patches_xy_offsets,
                )
                if max_patches_per_task is None
                else max_patches_per_task
            )
            for patches_xy_offsets_chunk in divide_chunks(
                patches_xy_offsets, max_patches_in_this_baseurl,
            ):
                for band in self.bands:
                    self.extraction_tasks.append(
                        S2CloudExtractorTask(
                            task_type='extract',
                            storage_gs_path=self.storage_gs_path,
                            base_SAFE_url=base_url,
                            mgrs_tile=mgrs_tile,
                            mgrs_tile_geometry=mgrs_tile_geometry,
                            sensing_time=sensing_time,
                            sensing_times_len=len(
                                sensing_times_per_mgrs_tile[mgrs_tile],
                            ),
                            sensing_time_idx=int(
                                np.argwhere(
                                    np.r_[sensing_times_per_mgrs_tile[mgrs_tile]]
                                    == sensing_time,
                                )[0, 0],
                            ),
                            patches_xy_offsets=patches_xy_offsets_chunk,
                            band=band,
                            bands_len=len(self.bands),
                            band_idx=int(np.argwhere(np.r_[self.bands] == band)[0, 0]),
                            patch_size_m=self.patch_size_m,
                            task_tracking_table=self.task_tracking_table,
                            job_id=self.job_id + '.E',
                            filters=[i.to_json() for i in self.filters],
                        ),
                    )
        for task_id, task in enumerate(self.extraction_tasks):
            id_format = f'E{{{task_id+1}:0{len(str(len(self.extraction_tasks)))}d}}'
            task.task_id = eval("f'%s'" % id_format)

        print(f'created {len(self.extraction_tasks)} patch extraction tasks')

    def check_task_numbers(self):
        """
        there is an init task per patch, each patch contains dates and bands
        there is at least one get task per s2 tile. extraction several patches in one date and one band

        the total number of patches computed from the init tasks must be equal to the total
        number of patches computed from the get tasks
        """
        npatches_extracttasks = np.sum(
            [len(i['patches_coords']) for i in self.extraction_tasks],
        )
        npatches_inittasks = np.sum(
            [
                len(i['sensing_times']) * len(i['patches_coords'])
                for i in self.init_tasks
            ],
        ) * len(self.bands)
        print('number of extractions', npatches_inittasks, npatches_extracttasks)
        assert (
            npatches_extracttasks == npatches_inittasks
        ), 'number of patches in init and get tasks do not match'
        return True

    def check_task_tracking_table(self):
        if not self.bigquery_table_exists(self.task_tracking_table):
            self.create_task_tracking_table()
        else:
            print(f'task tracking table is {self.task_tracking_table}')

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

        # TODO(developer): Set table_id to the ID of the table to create.
        schema = [
            bigquery.SchemaField('timestamp', 'STRING', mode='REQUIRED'),
            bigquery.SchemaField('job_id', 'STRING', mode='REQUIRED'),
            bigquery.SchemaField('task_id', 'STRING', mode='REQUIRED'),
            bigquery.SchemaField('storage_gs_path', 'STRING', mode='REQUIRED'),
            bigquery.SchemaField('msg_type', 'STRING', mode='REQUIRED'),
            bigquery.SchemaField('msg_payload', 'STRING', mode='REQUIRED'),
        ]

        table = bigquery.Table(self.task_tracking_table, schema=schema)
        table = self.bigq_client.create_table(table)  # Make an API request.
        print(
            f'created table {table.project}.{table.dataset_id}.{table.table_id}',
        )


async def post(
    session: aiohttp.ClientSession,
    service_url: str,
    json_data,
    headers,
) -> str:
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

    headers = {
        'Authorization': f'Bearer {id_token}',
        'Content-Type': 'application/json',
    }

    async with aiohttp.ClientSession() as session:
        tasks = []
        for params in params_dict:
            print('posting')
            tasks.append(
                post(
                    session=session,
                    service_url=service_url,
                    json_data=json.dumps(params),
                    headers=headers,
                ),
            )
        # asyncio.gather() will wait on the entire task set to be
        # completed.  If you want to process results greedily as they come in,
        # loop over asyncio.as_completed()
        htmls = await asyncio.gather(*tasks, return_exceptions=True)
        return htmls
