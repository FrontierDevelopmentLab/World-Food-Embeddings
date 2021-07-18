import zarr
from gcsfs.mapping import GCSMap
from zarr.meta import json_dumps
from zarr.meta import json_loads


def is_zarr_key(key):
    return key.endswith('.zarray') or key.endswith('.zgroup') or key.endswith('.zattrs')


def is_array(key):
    return (
        key.endswith('data') or
        key.endswith('mask') or
        key.endswith('percentiles_0to100_5incr') or
        key.endswith('timestamps')
    )


def list_all_dirs(gcs, gsc_root_dir):
    res = []
    # Tile level
    dirs = gcs.listdir(gsc_root_dir, detail=False)
    res.extend([key for key in dirs if is_zarr_key(key)])
    for d in dirs:  # patch level
        if is_zarr_key(d):
            res.append(d)
        patch_dirs = gcs.listdir(d, detail=False)
        for p_d in patch_dirs:  # data level
            if is_zarr_key(p_d):
                res.append(p_d)
            data_dirs = gcs.listdir(p_d, detail=False)
            for d_d in data_dirs:
                if is_zarr_key(d_d):
                    res.append(d_d)
                if is_array(d_d):
                    d_d += '/.zarray'
                    res.append(d_d)

    return res


def load_meta_json(gcs, key):
    with gcs.open(key, 'rb') as f:
        return json_loads(f.read())


def listdir_consolidate_metadata(gcs, gcs_root_path, json_key=None):
    """Function to consolidate zarr dataset metadata using listdir.
    It is implemented to be faster than zarr implementation when network
    is slow

    Args:
        gcs ([type]): a gcsFileSystem session.
                      Ex: gcsfs.GCSFileSystem(token="../../google_auth.json")
        gcs_root_path ([type]): path in gcp bucket.
                      Ex: bucket/dataset/"
    """
    print("Create group if it doesn't exist..")
    zarr.open(
        GCSMap(gcs_root_path),
        storage_options={'token': json_key},
    )
    print('Getting dirs...')
    all_dirs = list_all_dirs(gcs, gcs_root_path)

    print('Loading dirs and arrays metadata jsons...')
    out = {
        'zarr_consolidated_format': 1,
        'metadata': {
            key.replace(gcs_root_path, ''): load_meta_json(gcs, key) for key in all_dirs
        },
    }
    print('Saving to bucket zmetadata file')
    with gcs.open(f'{gcs_root_path}.zmetadata', 'wb') as f:
        f.write(json_dumps(out))
