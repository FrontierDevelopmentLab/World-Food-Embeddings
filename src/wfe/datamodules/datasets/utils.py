import asyncio
from datetime import datetime
from itertools import chain
from itertools import compress
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
from typing import Union

import gcsfs
import numpy as np
import torch
import zarr
from gcsfs.mapping import GCSMap
from torch import Tensor
from zarr.meta import json_dumps
from zarr.meta import json_loads


def open_zarr_group(root_dir: str, token: Optional[str] = None, mode: str = 'r+'):
    if 'gcs://' in root_dir:
        # Need to change spawn method in order to work with torch
        torch.multiprocessing.set_start_method('spawn', force=True)
        gcs = gcsfs.GCSFileSystem(token=token)
        zarr_group = zarr.open_consolidated(GCSMap(root_dir, gcs=gcs), mode=mode)
    else:
        zarr_group = zarr.open_consolidated(root_dir, mode=mode)

    return zarr_group


def get_zarr_arrays_by_name(name, zarr_group):
    return list(filter(lambda item: item[0] == name, zarr_group.arrays(recurse=True)))


def get_tile_from_zarr_array(zarr_array):
    return zarr_array.name.split('/')[1]


def convert_timestamps_to_dates(timestamps: np.ndarray) -> np.ndarray:
    return np.array(
        list(map(lambda x: datetime.strptime(x, '%Y-%m-%d %H:%M:%S.%f'), timestamps)),
    )


def is_zarr_key(key):
    return key.endswith('.zarray') or key.endswith('.zgroup') or key.endswith('.zattrs')


def is_array(key):
    return (
        key.endswith('data')
        or key.endswith('mask')
        or key.endswith('percentiles_0to100_5incr')
        or key.endswith('timestamps')
    )


async def path_exists(fs, paths):
    out = await asyncio.gather(
        *(fs._exists(path) for path in paths),
    )  # fetches data concurrently
    return list(compress(paths, out))


async def look_for_files_in_paths(fs, paths, file_extensions=['.zarray', '.zgroup', '.zattrs']):
    res = []
    extended_paths = []
    for p in paths:
        extended_p = map(lambda ext: f'{p}/{ext}', file_extensions)
        extended_paths.extend(extended_p)
    res = await path_exists(fs, extended_paths)
    return res


def inorder_ls(
    fs: Any, path: str, exclude: Optional[List] = [], maxdepth: Optional[int] = 0, detail: bool = False,
) -> List:
    """Traverse in order all files in path using ls.

    Args:
        fs (Any): A file system object that supports ls and isdir methods
        path (str): the gcs:// path in bucket
        maxdepth (int, optional): Max recursive depth. Defaults to 0.

    Yields:
        [List]: List of paths in current depth.
    """
    depth = maxdepth
    exclude_dir = any([path.endswith(item) for item in exclude])
    if not exclude_dir and fs.isdir(path) and depth > 0:
        depth -= 1
        path_dirs = fs.ls(path, detail=detail)
        yield path_dirs
        yield list(
            chain.from_iterable(
                elems
                for p in path_dirs
                for elems in inorder_ls(fs, p, exclude, depth)
                if fs.isdir(p)
            ),
        )
    else:
        yield []


def get_files_in_path(fs, path, include=[], maxdepth=0):
    files_gen = chain.from_iterable(inorder_ls(fs, path, maxdepth))
    return list(
        filter(lambda x: any([x.endswith(item) for item in include]), files_gen),
    )


def get_zarr_files_in_path(
    fs,
    path,
    include_arrays=['/data', '/mask', '/percentiles_0to100_5incr', '/timestamps'],
    maxdepth=3,
):
    files_gen = chain.from_iterable(inorder_ls(fs, path, maxdepth))


def load_meta_json(gcs, key):
    with gcs.open(key, 'rb') as f:
        return json_loads(f.read())


def remove_root_from_key(key, root):
    root = root.replace('gcs://', '')
    return key.replace(root + '/', '')  # remove / first char


async def ls_consolidate_metadata(gcs, async_gcs, path, exclude, maxdepth=4):
    print(f"Create group if it doesn't exist for {path}")
    zarr.open(
        GCSMap(path, gcs=gcs),
    )
    print(f'Getting dirs excluding recursion on {exclude}')
    gen = inorder_ls(
        gcs, path,
        exclude=exclude, maxdepth=maxdepth, detail=False,
    )
    gen = chain.from_iterable(chain([[path]], gen))

    zarr_files = await look_for_files_in_paths(async_gcs, gen, file_extensions=['.zarray', '.zgroup', '.zattrs'])
    print('Loading dirs and arrays metadata jsons...')
    out = {
        'zarr_consolidated_format': 1,
        'metadata': {
            remove_root_from_key(key, path): load_meta_json(gcs, key)
            for key in zarr_files
        },
    }
    print('Saving to bucket zmetadata file')
    with gcs.open(f'{path}/.zmetadata', 'wb') as f:
        f.write(json_dumps(out))


def listdir_consolidate_metadata(gcs, gcs_root_path):
    """Function to consolidate zarr dataset metadata using listdir.
    It is implemented to be faster than zarr implementation when network
    is slow

    Args:
        gcs ([type]): a gcsFileSystem session.
                      Ex: gcsfs.GCSFileSystem(token="../../google_auth.json")
        gcs_root_path ([type]): path in gcp bucket.
                      Ex: bucket/dataset/"
    """
    print(f"Create group if it doesn't exist for {gcs_root_path}")
    zarr.open(
        GCSMap(gcs_root_path, gcs=gcs),
    )
    print('Getting dirs...')
    all_dirs = list_all_dirs(gcs, gcs_root_path)

    print('Loading dirs and arrays metadata jsons...')

    out = {
        'zarr_consolidated_format': 1,
        'metadata': {
            remove_root_from_key(key, gcs_root_path): load_meta_json(gcs, key)
            for key in all_dirs
        },
    }
    print('Saving to bucket zmetadata file')
    with gcs.open(f'{gcs_root_path}/.zmetadata', 'wb') as f:
        f.write(json_dumps(out))


class PadCollate:
    """
    A variant of collate_fn that pads according to the longest sequence in a batch of sequences.
    Based on
    - https://discuss.pytorch.org/t/dataloader-for-various-length-of-data/6418/8
    - https://github.com/pytorch/pytorch/blob/master/torch/utils/data/_utils/collate.py
    """

    def __init__(self, dim: Union[int, Tuple[int, ...]] = 0):
        """
        Args:
            dim (int): the dimension to be padded (dimension of time in sequences).
        """
        self.dim = [dim] if isinstance(dim, (int, np.int64, np.int32)) else list(dim)

    def _pad_tensor(
        self,
        vec: Tensor,
        pad: Union[int, List[int]],
        dim: Union[int, List[int]],
    ) -> Tensor:
        """
        Args:
            vec (Tensor): tensor to pad.
            pad (int, list(int)): the size to pad to. Must be the same size as `dim`.
            dim (int, list(int)): dimensions to pad. Must be the same size as `pad`.
        Returns:
            A new tensor padded to `pad` in dimension `dim`.
        """
        dim = [dim] if isinstance(dim, (int, np.int64, np.int32)) else list(dim)
        pad = [pad] if isinstance(pad, (int, np.int64, np.int32)) else list(pad)
        assert len(dim) == len(pad)
        for d, p in zip(dim, pad):
            pad_size = list(vec.shape)
            pad_size[d] = p - vec.shape[d]
            vec = torch.cat([vec, torch.zeros(*pad_size)], dim=d)
        return vec

    def pad_collate(
        self,
        batch: List[Tensor],
        dim: Optional[Union[int, List[int]]] = None,
    ) -> Tensor:
        """
        Args:
            batch (list): list of tensors.
            dim (int, list(int)): dimensions to pad. Overrides `self.dim`.
        Returns:
            A 5D tensor (B, T, C, H, W), with padded 4D tensors from `batch`.
        """
        dim = self.dim if dim is None else dim
        dim = [dim] if isinstance(dim, (int, np.int64, np.int32)) else list(dim)
        # Find longest sequence in either dimension.
        max_len = np.array([x.shape for x in batch], dtype=int).max(axis=0)
        # Pad according to max_len.
        batch = [self._pad_tensor(x, pad=max_len[dim], dim=dim) for x in batch]
        # Stack all.
        return torch.stack(batch, dim=0)

    def __call__(self, batch: List[Dict]) -> Dict:
        # NOTE: currently not collating timestamps.
        # Pad images on time dimension only.
        images = self.pad_collate([x['patch'] for x in batch], dim=[0])
        item = {
            'patch': images,
            'mask': self.pad_collate([x['mask'] for x in batch], dim=[0]),
        }

        if 'label' in batch[0]:
            labels = self.pad_collate([x['labels'] for x in batch], dim=[0])
            item.update({'labels': labels})

        return item
