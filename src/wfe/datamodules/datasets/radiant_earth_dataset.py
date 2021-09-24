import _pickle as cPickle
import bz2
import json
import os
import pickle
import tarfile
from pathlib import Path
from typing import Callable
from typing import Optional
from skimage.exposure import rescale_intensity
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from progressbar import progressbar as pbar
from skimage.io import imread
from torch.utils.data import Dataset
from wfe.utils import subplots


def decompress_pickle(file):
    data = bz2.BZ2File(file, 'rb')
    data = cPickle.load(data)
    return data


class RadiantEarthCachedDataset(Dataset):
    def __init__(self, chip_files, transform=None):
        super().__init__()
        self.chip_files = chip_files
        self.transform = transform

    def __getitem__(self, index: int):
        item = decompress_pickle(self.chip_files[index])
        item['chip'] = rescale_intensity(item['chip'], out_range=np.uint8)
        item['field_ids'] = item['field_ids'].astype(np.int32)
        if self.transform is not None:
            item = self.transform(item)

        return item

    def __len__(self):
        return len(self.chip_files)


class RadiantEarthSourceDataset(Dataset):
    """
    this is the original Radient Earth code wrapper in a class for easier use
    """

    DOWNLOAD_S1 = (
        False  # If you set this to true then the Sentinel-1 data will be downloaded
    )

    # Select which imagery bands you'd like to download here
    DOWNLOAD_BANDS = {
        'B01': True,
        'B02': True,
        'B03': True,
        'B04': True,
        'B05': True,
        'B06': True,
        'B07': True,
        'B08': True,
        'B8A': True,
        'B09': True,
        'B11': True,
        'B12': True,
        'CLM': True,
    }

    def __init__(
        self,
        basedir: str,
        split: str,
        transform: Optional[Callable] = None,
        chipid_prefix='',
        FOLDER_BASE='ref_south_africa_crops_competition_v1',
    ):

        assert split in ['test', 'train']
        self.transofrm = transform
        self.basedir = basedir
        self.FOLDER_BASE = FOLDER_BASE
        self.split = split
        self.collection_id = f'{self.basedir}/{self.FOLDER_BASE}_{self.split}_labels'
        self.field_info = None
        self.df = None
        self.raster_values = None
        self.chipid_prefix = chipid_prefix
        self.transform = None
        # initialize
        self.get_df()
        self.chips = self.get_chips()

    def __getitem__(self, index: int):
        r = self.chips[index].as_dict()
        if self.transform:
            r = self.transform(r)
        return r

    def __len__(self):
        return len(self.chips)

    def get_raster_values(self):
        if self.raster_values is None:
            with open(f'{self.collection_id}/_common/raster_values.json') as f:
                self.raster_values = json.load(f)

        return self.raster_values

    def get_field_info(self):
        if self.field_info is None:
            self.field_info = pd.read_csv(
                f'{self.collection_id}/_common/field_info_{self.split}.csv',
            )

        return self.field_info

    def download_archive(self, archive_name):
        if os.path.exists(self.basedir + '/' + archive_name.replace('.tar.gz', '')):
            return

        print(f'Downloading {archive_name} ...')
        download_url = (
            f'https://radiant-mlhub.s3.us-west-2.amazonaws.com/archives/{archive_name}'
        )
        download_file(download_url, self.basedir)
        print(f'Extracting {archive_name} ...')
        with tarfile.open(f'{self.basedir}/{archive_name}') as tfile:
            tfile.extractall(path=self.basedir)
        os.remove(f'{self.basedir}/{archive_name}')

    def download(self):
        # Download the labels
        labels_archive = f'{self.FOLDER_BASE}_{split}_labels.tar.gz'
        download_archive(labels_archive)

        # Download Sentinel-1 data
        if self.DOWNLOAD_S1:
            s1_archive = f'{self.FOLDER_BASE}_{split}_source_s1.tar.gz'
            download_archive(s1_archive)

        for band, download in self.DOWNLOAD_BANDS.items():
            if not download:
                continue
            s2_archive = f'{self.FOLDER_BASE}_{split}_source_s2_{band}.tar.gz'
            download_archive(s2_archive)

    def resolve_path(self, base, path):
        return Path(os.path.join(base, path)).resolve()

    def get_df(self):
        if self.df is None:
            self.df = self.load_df()

        return self.df

    def load_df(self):

        metadata_file = f'{self.collection_id}/metadata.parquet'
        if os.path.isfile(metadata_file):
            print(f'{self.split}: reading existing metadata file')
            return pd.read_parquet(metadata_file)

        print(f'{self.split}: building metadata file', flush=True)
        split = self.collection_id.split('_')[-2]
        collection = json.load(open(f'{self.collection_id}/collection.json'))
        rows = []
        item_links = []
        for link in collection['links']:
            if link['rel'] != 'item':
                continue
            item_links.append(link['href'])

        for item_link in pbar(item_links):
            item_path = f'{self.collection_id}/{item_link}'
            current_path = os.path.dirname(item_path)
            item = json.load(open(item_path))
            chip_id = item['id'].split('_')[-1]
            for asset_key, asset in item['assets'].items():
                rows.append(
                    [
                        chip_id,
                        None,
                        None,
                        asset_key,
                        str(self.resolve_path(current_path, asset['href'])),
                    ],
                )

            for link in item['links']:
                if link['rel'] != 'source':
                    continue
                source_item_id = link['href'].split('/')[-2]

                if source_item_id.find('_s1_') > 0 and not self.DOWNLOAD_S1:
                    continue
                elif source_item_id.find('_s1_') > 0:
                    for band in ['VV', 'VH']:
                        asset_path = Path(
                            f'{self.basedir}/{self.FOLDER_BASE}_{split}_source_s1/{source_item_id}/{band}.tif',
                        ).resolve()
                        date = '-'.join(source_item_id.split('_')[10:13])

                        rows.append(
                            [chip_id, f'{date}T00:00:00Z', 's1', band, asset_path],
                        )

                if source_item_id.find('_s2_') > 0:
                    for band, download in self.DOWNLOAD_BANDS.items():
                        if not download:
                            continue

                        asset_path = str(
                            Path(
                                f'{self.basedir}/{self.FOLDER_BASE}_{split}_source_s2_{band}/{source_item_id}_{band}.tif',
                            ).resolve(),
                        )
                        date = '-'.join(source_item_id.split('_')[10:13])
                        rows.append(
                            [chip_id, f'{date}T00:00:00Z', 's2', band, asset_path],
                        )

        r = pd.DataFrame(
            rows,
            columns=['chip_id', 'datetime', 'satellite_platform', 'asset', 'file_path'],
        )
        r.to_parquet(metadata_file)
        return r

    def get_chips(self):
        r = []
        chip_groups = self.df.groupby('chip_id')
        for chip_id in pbar(np.unique(self.df.chip_id)):
            r.append(
                RadiantEarthChip(
                    chip_groups.get_group(chip_id).copy(), self.chipid_prefix,
                ),
            )

        return r


class RadiantEarthChip:
    def __init__(self, chip_assets, chipid_prefix=''):
        """
        chip_assets: a dataframe from REDataset with all rows with the assets of a single chip_id
        """
        assert len(np.unique(chip_assets.chip_id)) == 1
        self.chip_id = chipid_prefix + chip_assets.chip_id.values[0]
        self.chip_assets = chip_assets
        self.timesteps = np.sort(np.unique(self.chip_assets.dropna().datetime))
        self.field_ids = None
        self.labels = None
        self.chip = None
        self.geometry = None
        self.bbox = None
        self.chipid_prefix = chipid_prefix

        self.bands = [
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
            'CLM',
        ]
        self.rgb_bands = ['B02', 'B03', 'B04']
        self.non_rgb_bands = [band for band in self.bands if band not in self.rgb_bands]
        self.has_labels = sum(self.chip_assets.asset.values == 'labels') > 0

    def as_dict(self):
        geometry, bbox = self.read_geometry_bbox()
        return {
            'chip_id': self.chip_id,
            'chip': self.read_chip(),
            'timesteps': self.timesteps,
            'labels': self.read_labels(),
            'field_ids': self.read_field_ids(),
            'bands': self.bands,
            'timesteps_withno_clouds': self.timesteps_withno_clouds(),
            'geometry': geometry,
            'bbox': bbox,
        }

    def read_rgb(self):
        r = []
        k = self.chip_assets
        for timestep in self.timesteps:
            r.append(
                np.r_[
                    [
                        imread(i)
                        for i in k[
                            (k.datetime == timestep) & (k.asset.isin(self.rgb_bands))
                        ]
                        .sort_values(by='asset', ascending=False)
                        .file_path
                    ]
                ],
            )
        return np.r_[r]

    def timesteps_withno_clouds(self):
        """
        assumes last band is CLM (cloud mask).
        a chip timestep has clouds if CLM!=0 or pixels mean>60
        returns a 0,1 vector of len timesteps indicating which timestep has no clouds
        """
        return np.r_[
            [np.mean(k[:-1]) < 60 and k[-1].sum() == 0 for k in self.read_chip()]
        ].astype(int)

    def read_chip(self):
        if self.chip is None:
            r = []
            k = self.chip_assets
            for timestep in self.timesteps:
                kt = k[k.datetime == timestep]
                r.append(
                    np.r_[
                        [
                            imread(kt[kt.asset == band].file_path.values[0])
                            for band in self.bands
                        ]
                    ],
                )
            self.chip = np.r_[r]
        return self.chip

    def read_field_ids(self):
        if self.field_ids is None:
            self.field_ids = imread(
                self.chip_assets[self.chip_assets.asset == 'field_ids']
                .iloc[0]
                .file_path,
            )
        return self.field_ids

    def read_labels(self):
        if self.labels is None and self.has_labels:
            self.labels = imread(
                self.chip_assets[self.chip_assets.asset == 'labels'].iloc[0].file_path,
            )
        return self.labels

    def read_geometry_bbox(self):
        if self.geometry is None:
            fname = (
                self.chip_assets[self.chip_assets.asset == 'field_ids']
                .iloc[0]
                .file_path.replace('field_ids.tif', 'stac.json')
            )
            with open(fname) as f:
                s = json.load(f)

            self.geometry = s['geometry']
            self.bbox = s['bbox']
        return self.geometry, self.bbox

    def read_timestep(self, timestep):
        assert (
            timestep in self.timesteps
        ), f'{timestep} does not exist in chip {self.chip_id}'

        k = self.chip_assets

        krgb = np.r_[
            [
                imread(i)
                for i in k[(k.datetime == timestep) & (k.asset.isin(self.rgb_bands))]
                .sort_values(by='asset', ascending=False)
                .file_path
            ]
        ]

        kbands = np.r_[
            [
                imread(
                    k[(k.datetime == timestep) & (k.asset == band)].file_path.values[0],
                )
                for band in self.non_rgb_bands
            ]
        ]

        kids = self.read_field_ids()
        klab = self.read_labels()

        return krgb, kbands, kids, klab

    def sample_field_pixel_label_pairs(self):
        """
        samples a pixel from a field, then samples a pixel from a different field
        does the process many times
        returns the pct of times the labels of those pixels are the same
        """
        fids = self.read_field_ids()
        labels = self.read_labels()

        nz = np.argwhere(fids != 0)
        fl = pd.DataFrame(
            [[fids[tuple(i)], labels[tuple(i)]] for i in nz],
            columns=['field_id', 'label'],
        )
        k = []
        for _ in range(100):
            k1 = fl.sample(1).iloc[0]
            ne = fl.field_id != k1.field_id
            if np.sum(ne) != 0:
                k2 = fl[ne].sample(1).iloc[0]
                k.append(k1.label == k2.label)
            else:
                k.append(True)
        return np.mean(k)

    def plot_timestep(self, timestep, include_histograms=False):
        krgb, kbands, kfield_ids, klabel = self.read_timestep(timestep)
        if np.mean(kbands) > 60 or kbands[-1].sum() != 0:
            return
        krgb[krgb > 60] = 60
        krgb = krgb / 60

        for img, info, ax in zip(
            [krgb.transpose(1, 2, 0), kfield_ids, klabel] + list(kbands),
            ['rgb ' + timestep[:10], 'field_ids', 'labels'] + self.non_rgb_bands,
            subplots(len(kbands) + 3, n_cols=13, usizex=3, usizey=3),
        ):
            if info == 'labels':
                if img is not None:
                    ax.imshow(
                        img, vmin=0, vmax=9, cmap=plt.cm.tab10, interpolation='none',
                    )
            else:
                ax.imshow(img)
            plt.title(info)
        plt.tight_layout()

        if include_histograms:
            for img, info, ax in zip(
                [krgb.transpose(1, 2, 0), kfield_ids, klabel] + list(kbands),
                ['rgb ' + timestep[:10], 'field_ids', 'labels'] + self.non_rgb_bands,
                subplots(len(kbands) + 3, n_cols=13, usizex=3, usizey=3),
            ):
                ax.hist(img.flatten(), bins=60)
                plt.title(info)

            plt.tight_layout()

    def plot_rgb_hist(self):
        rgb = self.read_rgb()
        for i, ax in zip(range(len(rgb) * 2), subplots(len(rgb), n_cols=12)):
            img = rgb[i // 2].transpose(1, 2, 0)
            if i % 2 == 0:
                if img.mean() < 60:
                    img[img > 60] = 60
                    img = img / 60
                    plt.imshow(img)
                    # plt.title(t.timesteps[i][:10]+(" ** CLOUD **" if np.alltrue(img.mean(axis=(0,1))>60) else ""))
                    plt.title(
                        self.timesteps[i][:10]
                        + (' ** CLOUD **' if img.mean() > 60 else ''),
                    )
                    plt.axis('off')
            else:
                plt.hist(img.flatten(), bins=100)
                plt.axvline(img.mean(), color='black')
                plt.xlim(0, 255)
        plt.tight_layout()
