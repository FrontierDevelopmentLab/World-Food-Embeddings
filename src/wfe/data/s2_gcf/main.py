import numpy as np
import xarray as xr


def create_patch_test(request):
    """HTTP Cloud Function.
    deploy with:
    gcloud functions deploy create_patch_test --runtime python38
    --trigger-http   --allow-unauthenticated --memory 512
    Args:
        request (flask.Request): The request object.
        <http://flask.pocoo.org/docs/1.0/api/#flask.Request>
    Returns:
        The response text, or any set of values that can be turned into a
        Response object using `make_response`
        <http://flask.pocoo.org/docs/1.0/api/#flask.Flask.make_response>.
    """
    # Now, new data can be appended to the existing dataset

    data_1 = xr.DataArray(
        np.random.randint(5, size=(1, 4, 256, 256, 32), dtype=np.uint16),
        dims=('patch', 'bands', 'x', 'y', 'timeseries'),
        coords={'bands': ['B1', 'B2', 'B3', 'B4'], 'timeseries': ['2020-08-05'] * 32},
        attrs={'coords': (158, 23)},
    )
    ds_1 = xr.Dataset({'s2': data_1})

    ds_1.to_zarr('gs://fran_test/test.zarr', group='zarr', append_dim='patch')

    return 'New patched added!'
