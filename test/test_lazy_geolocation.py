"""Joint computation must keep independent geolocation splines separate."""

from types import SimpleNamespace

import dask.array as da
import numpy as np
import xarray as xr

from xsar.sentinel1_dataset import Sentinel1Dataset


def test_load_preserves_geolocation():
    geoloc = xr.Dataset(
        {
            "latitude": (("line", "sample"), [[10.0, 10.0], [12.0, 12.0]]),
            "longitude": (("line", "sample"), [[40.0, 44.0], [40.0, 44.0]]),
        },
        coords={"line": [0, 2], "sample": [0, 4]},
    )
    template = xr.DataArray(
        da.empty((3, 5), chunks=(2, 3)),
        dims=("line", "sample"),
        coords={"line": np.arange(3), "sample": np.arange(5)},
    )
    meta = SimpleNamespace(geoloc=geoloc, cross_antimeridian=False, _bursts={"burst": np.empty(0)})
    scene = SimpleNamespace(sar_meta=meta, _da_tmpl=template)
    ds = Sentinel1Dataset._load_from_geoloc(scene, ["latitude", "longitude"])

    assert ds.latitude.chunks == ds.longitude.chunks == template.chunks
    latitude = ds.latitude.values.copy()
    longitude = ds.longitude.values.copy()
    np.testing.assert_allclose(latitude, 10 + np.indices(template.shape)[0])
    np.testing.assert_allclose(longitude, 40 + np.indices(template.shape)[1])

    ds.load()
    np.testing.assert_array_equal(ds.latitude, latitude)
    np.testing.assert_array_equal(ds.longitude, longitude)
