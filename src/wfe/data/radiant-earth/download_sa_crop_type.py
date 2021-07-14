#!/usr/bin/env python
import os
import tarfile
from argparse import ArgumentParser

from radiant_mlhub import Collection
from radiant_mlhub import get_session


def download(collection_id: str, path: str) -> None:
    print(f'Downloading {collection_id}...')
    collection = Collection.fetch(collection_id)
    path_gz = collection.download(path)
    tar = tarfile.open(path_gz, 'r:gz')
    tar.extractall(path=path)
    tar.close()
    os.remove(path_gz)


if __name__ == '__main__':
    '''
    First create an account at https://dashboard.mlhub.earth/ and, if needed, create a new API key.
    The easiest way to configure a profile is using the mlhub configure CLI tool:
    >> mlhub configure
    and copy-paste your API key.
    '''

    parser = ArgumentParser()
    parser.add_argument('--path', type=str)
    parser.add_argument('--api-key', type=str, default=None)
    args = parser.parse_args()

    if args.api_key:
        os.environ['MLHUB_API_KEY'] = args.api_key
    else:
        session = get_session()

    collections = [
        'ref_south_africa_crops_competition_v1_train_labels',
        # Comment this out if you do not wish to download the Sentinel-1 Data
        'ref_south_africa_crops_competition_v1_train_source_s1',
        'ref_south_africa_crops_competition_v1_train_source_s2',
        'ref_south_africa_crops_competition_v1_test_labels',
        # Comment this out if you do not wish to download the Sentinel-1 Data
        'ref_south_africa_crops_competition_v1_test_source_s1',
        'ref_south_africa_crops_competition_v1_test_source_s2',
    ]

    for c in collections:
        download(collection_id=c, path=args.path)
