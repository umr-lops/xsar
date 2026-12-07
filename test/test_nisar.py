"""
Tests NisarMeta / NisarDataset sur un produit RSLC réel.

Fichier de test : NISAR_TEST_RSLC (variable d'environnement), par défaut la frame
077 d'ISAIAS (al092026) du 2026-10-09, mode 0005_NADV (bande B 5 MHz, VH/VV).
"""

import os
import pickle
import warnings

import numpy as np
import pytest
import shapely

warnings.filterwarnings("ignore")
import xsar  # noqa: E402
from xsar.utils import config as xsar_config  # noqa: E402

RSLC = os.environ.get(
    "NISAR_TEST_RSLC",
    "/scale/project/lops-siam-ross-public/data/satellite/sar/nisar/archive/RSLC/0005/2026/10/09/"
    "NISAR_L1_PR_RSLC_032_127_D_077_0005_NADV_A_20261009T003044_20261009T003113_P05023_N_F_J_001.h5",
)
pytestmark = pytest.mark.skipif(not os.path.exists(RSLC), reason="NISAR test product not available")

# Land polygons for the land mask: 'land_mask' of ~/.xsar/config.yml, else NISAR_TEST_LAND_SHP
# (e.g. Natural Earth ne_10m_land.shp); without either, the land-mask check is skipped.
LAND_SHP = xsar_config.get("land_mask") or os.environ.get("NISAR_TEST_LAND_SHP")
if LAND_SHP and not xsar_config.get("land_mask"):
    xsar.NisarMeta.set_mask_feature("land", LAND_SHP)

BLOCK = dict(line=slice(20000, 20256), sample=slice(3000, 3256))


@pytest.fixture(scope="module")
def meta():
    return xsar.NisarMeta(RSLC)


@pytest.fixture(scope="module")
def xsar_obj():
    return xsar.NisarDataset(RSLC)


def test_open_dataset_dispatch():
    ds = xsar.open_dataset(RSLC)
    assert ds.attrs["platform"] == "NISAR" and ds.attrs["product"] == "RSLC"
    ds2 = xsar.open_dataset("NISAR_DS:%s:B" % RSLC)
    assert ds2.attrs["frequency"] == "B"


def test_meta(meta):
    assert meta.swath == "SM"
    assert meta.pols == "VH VV"
    assert meta.orbit_pass == "Descending"
    assert meta.footprint.is_valid
    # emprise cohérente avec identification/boundingPolygon
    official = meta.reader.footprint
    assert meta.footprint.intersection(official).area / official.area > 0.95
    assert meta.time_range.left.isoformat().startswith("2026-10-09T00:30:44")


def test_meta_pickle(meta):
    m2 = pickle.loads(pickle.dumps(meta))
    assert m2.name == meta.name and m2.footprint.equals(meta.footprint)


def test_coords2ll_roundtrip(meta):
    lines = np.array([100.0, 22800.0, 45000.0])
    samples = np.array([200.0, 3192.0, 6000.0])
    lon, lat = meta.coords2ll(lines, samples)
    l2, s2 = meta.ll2coords(lon, lat)
    np.testing.assert_allclose(l2, lines, atol=1.0)
    np.testing.assert_allclose(s2, samples, atol=1.0)
    g = meta.reader.geoloc.interp(line=lines[1], sample=samples[1])
    np.testing.assert_allclose([lon[1], lat[1]], [float(g.longitude), float(g.latitude)], atol=1e-6)


def test_variables(xsar_obj):
    ds = xsar_obj.dataset
    for v in ["digital_number", "sigma0_raw", "sigma0", "nesz", "gamma0", "negz", "sigma0_lut",
              "gamma0_lut", "noise_lut", "incidence", "elevation", "altitude", "longitude", "latitude",
              "azimuth_time", "slant_range_time", "velocity", "valid_mask", "ground_heading",
              "land_mask", "sampleSpacing", "lineSpacing"]:
        assert v in ds, v
    assert ds.digital_number.dtype == np.complex64
    assert ds.sizes == {"pol": 2, "line": 45600, "sample": 6385}


def test_sigma0_matches_reader(xsar_obj):
    ds = xsar_obj.dataset.isel(**BLOCK)
    r = xsar_obj.sar_meta.reader
    cal = r.datatree["calibration_luts"].to_dataset()
    _, dsr = r.load_digital_number()
    dn = dsr.digital_number.isel(**BLOCK)
    lut = cal.sigma0_lut.interp(line=dn.line, sample=dn.sample)
    ref = (np.abs(dn) ** 2 / lut ** 2).values
    np.testing.assert_allclose(ds.sigma0_raw.values, ref, rtol=1e-5)
    s0 = 10 * np.log10(float(ds.sigma0.sel(pol="VV").mean()))
    assert -20 < s0 < -5
    assert float(ds.nesz.mean()) < float(ds.sigma0_raw.sel(pol="VV").mean()) / 10


def test_geoloc_vars(xsar_obj):
    ds = xsar_obj.dataset.isel(**BLOCK)
    inc = float(ds.incidence.mean())
    assert 33 < inc < 48
    np.testing.assert_allclose(1 / ds.sigma0_lut.values ** 2, np.sin(np.radians(ds.incidence.values)), rtol=0.01)
    hd = float(ds.ground_heading.mean())
    assert abs(hd - float(xsar_obj.sar_meta.platform_heading)) < 2
    assert float(ds.altitude.max()) == 0.0


def test_times(xsar_obj):
    ds = xsar_obj.dataset
    t0 = ds.azimuth_time.isel(line=0, sample=0).values
    assert str(t0).startswith("2026-10-09T00:30:44")
    dt = (ds.azimuth_time.isel(line=1, sample=0) - ds.azimuth_time.isel(line=0, sample=0)).values
    assert abs(dt / np.timedelta64(1, "ns") - xsar_obj.sar_meta.image["azimuthTimeInterval"] * 1e9) < 1
    srt = float(ds.slant_range_time.isel(line=0, sample=0))
    assert abs(srt * 299792458.0 / 2 - float(xsar_obj.sar_meta.image["nearSlantRange"])) < 1e-3
    v = float(ds.velocity.isel(line=22800))
    assert 7400 < v < 7700


def test_valid_mask(xsar_obj):
    vm = xsar_obj.dataset.valid_mask.isel(line=slice(0, None, 64), sample=slice(0, None, 64)).values
    assert vm.mean() > 0.9


@pytest.mark.skipif(not LAND_SHP, reason="no land polygons configured (land_mask / NISAR_TEST_LAND_SHP)")
def test_land_mask(xsar_obj):
    lm = xsar_obj.dataset.land_mask.isel(line=slice(0, None, 64), sample=slice(0, None, 64)).values
    # frame au large du Yucatán : majoritairement océan, un peu de terre possible
    assert lm.mean() < 0.5


def test_slicing(xsar_obj):
    sub = xsar_obj.dataset.isel(line=slice(10000, 12000), sample=slice(1000, 3000))
    xsar_obj.dataset = sub
    assert xsar_obj.sliced
    assert shapely.within(xsar_obj.footprint, xsar_obj.sar_meta.footprint.buffer(0.01))


def test_distinct_lazy_variables(xsar_obj):
    # régression : avec dask >= 2025, des clés dask identiques faisaient partager
    # le même résultat à longitude/latitude et au noise_lut des deux pols
    ds = xsar_obj.dataset.isel(line=slice(20000, 20004), sample=slice(3000, 3004))
    assert not np.allclose(ds.longitude.values, ds.latitude.values)
    assert not np.allclose(ds.nesz.sel(pol="VV").values, ds.nesz.sel(pol="VH").values)
    r = xsar_obj.sar_meta.reader.datatree["noise_luts"].noise_lut
    np.testing.assert_allclose(
        ds.noise_lut.sel(pol="VH").values,
        r.sel(pol="VH").interp(line=ds.line, sample=ds.sample).values, rtol=1e-5)
