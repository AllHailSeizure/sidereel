import numpy as np
import pytest
from sidereel.data import CATALOG, STARS, PLANETS
from sidereel.model import InitialBody, InitialSetup
from sidereel.initialization import build_system

def test_catalog_categories_have_traceable_properties():
    assert set(STARS) | set(PLANETS) <= set(CATALOG)
    assert {'star', 'planet', 'moon', 'asteroid'} <= {s.kind for s in CATALOG.values()}
    assert {'alpha_cen_a','alpha_cen_b','sirius_b','51_peg_b','hd_209458_b','moon','io','europa','ganymede','callisto','titan','vesta','eros','bennu'} <= set(CATALOG)
    for spec in CATALOG.values():
        for field in ('mass','radius') + (('temperature',) if spec.kind == 'star' else ()):
            value = getattr(spec, field)
            if value is not None:
                assert np.isfinite(value) and value > 0
            source = spec.sources[field]
            assert source.url.startswith('https://')
            assert source.version and source.retrieved and source.original_units and source.conversion
            assert source.status
    with pytest.raises(TypeError):
        CATALOG['sun'].sources['mass'] = None

def test_unknown_property_is_not_silently_estimated():
    peg = CATALOG['51_peg_b']
    assert peg.radius is None
    assert peg.sources['radius'].status == 'unknown'
    # Unknown radius does not block gravity; contact is not modeled.
    build_system(InitialSetup('Unknown radius', (InitialBody('peg', peg, (0,0), (0,0)),), .0001))


@pytest.mark.parametrize(('key', 'gm', 'radius'), [
    ('phobos', 0.0007087, 11.08),
    ('enceladus', 7.21037, 252.10),
    ('titania', 226.9, 788.9),
    ('triton', 1428.49546, 1352.60),
    ('charon', 106.1, 606.0),
])
def test_new_satellite_catalog_properties_use_jpl_units(key, gm, radius):
    spec = CATALOG[key]
    assert spec.kind == 'moon'
    assert spec.catalog_key == key
    assert spec.mass == pytest.approx(gm / 132712440041.279419, abs=0, rel=1e-12)
    assert spec.radius == pytest.approx(radius / 149597870.7, abs=0, rel=1e-12)
    assert spec.sources['mass'].original_value == gm
    assert spec.sources['radius'].original_value == radius
    assert spec.sources['mass'].original_units == 'km^3/s^2 (GM)'
    assert spec.sources['radius'].original_units == 'km'
    assert spec.sources['mass'].uncertainty > 0
    assert spec.sources['radius'].uncertainty > 0


@pytest.mark.parametrize(('key', 'kind', 'mass', 'radius', 'temp'), [
    ('eris', 'planet', 16600e18 / 1.98847e30, 1163 / 149597870.7, None),
    ('haumea', 'planet', 4006e18 / 1.98847e30, 1595 / 2 / 149597870.7, None),
    ('pallas', 'asteroid', 204.2e18 / 1.98847e30, 511 / 2 / 149597870.7, None),
    ('trappist_1', 'star', .0898, .1192 * 695700 / 149597870.7, 2566),
    ('trappist_1_e', 'planet', .692 * 3.986004e14 / 1.3271244e20, .920 * 6378.1 / 149597870.7, None),
    ('wasp_12_b', 'planet', 1.470 * 1.2668653e17 / 1.3271244e20, 1.965 * 71492 / 149597870.7, None),
])
def test_broader_catalog_uses_consistent_units(key, kind, mass, radius, temp):
    spec = CATALOG[key]
    assert spec.kind == kind
    assert spec.mass == pytest.approx(mass, abs=0, rel=1e-12)
    assert spec.radius == pytest.approx(radius, abs=0, rel=1e-12)
    assert spec.temperature == temp


def test_catalog_discloses_preliminary_and_asymmetric_measurements():
    mass = CATALOG['makemake'].sources['mass']
    assert mass.uncertainty is None
    assert mass.status.startswith('preliminary')
    assert CATALOG['wasp_12_b'].sources['mass'].uncertainty == (.069, .076)
    assert CATALOG['trappist_1_e'].sources['radius'].uncertainty == (.012, .013)
