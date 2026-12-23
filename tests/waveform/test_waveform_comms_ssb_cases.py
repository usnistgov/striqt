import pytest

from striqt.waveform.lib.comms import ssb_cases

# %% SSB_CASE_C_BANDS

# 3GPP TS 38.101-1 V20.1.0 Table 5.4.3.3-1 gives the first and last GSCN of the 30 kHz
# SSB entry of each band.
CASE_C_GSCN = {
    'n34': (5036, 5050),
    'n38': (6437, 6538),
    'n39': (4712, 4789),
    'n40': (5762, 5989),
    'n41': (6252, 6714),
    'n46': (8993, 9530),
    'n48': (7884, 7982),
    'n50': (3590, 3781),
    'n53': (6221, 6226),
    'n77': (7711, 8329),
    'n78': (7711, 8051),
    'n79': (8480, 8880),
    'n90': (6252, 6714),
    'n96': (9531, 10363),
    'n101': (4760, 4764),
    'n102': (9531, 9877),
    'n104': (9882, 10358),
}
CASE_B_GSCN = {'n5': (2183, 2224), 'n24': (3824, 3886), 'n66': (5285, 5488)}


def gscn_frequency(gscn: int) -> float:
    """return the SS block reference frequency (in Hz) of a GSCN in FR1 (3GPP TS
    38.104 Table 5.4.3.1-1)."""
    if gscn < 7499:
        # GSCN = 3N + (M - 3)/2 with M in {1, 3, 5}
        n, r = divmod(gscn + 1, 3)
        m = (1, 3, 5)[r]
        return n * 1200e3 + m * 50e3
    return 3000e6 + (gscn - 7499) * 1.44e6


def test_case_c_table_has_the_bands_of_the_sync_raster_table():
    assert set(ssb_cases.SSB_CASE_C_BANDS) == set(CASE_C_GSCN)


@pytest.mark.parametrize('band', list(CASE_C_GSCN))
def test_sync_raster_of_each_case_c_band_selects_case_c(band):
    lo, hi = ssb_cases.SSB_CASE_C_BANDS[band]
    for gscn in CASE_C_GSCN[band]:
        frequency = gscn_frequency(gscn)
        assert lo < frequency < hi
        assert ssb_cases.select_ssb_case(30e3, frequency) == 'c'


@pytest.mark.parametrize('band', list(CASE_B_GSCN))
def test_sync_raster_of_each_case_b_band_selects_case_b(band):
    for gscn in CASE_B_GSCN[band]:
        assert ssb_cases.select_ssb_case(30e3, gscn_frequency(gscn)) == 'b'


# %% select_ssb_case


@pytest.mark.parametrize('case', ['a', 'c'])
def test_case_letter_is_accepted_at_its_spacing_only(case):
    spacing = ssb_cases.SSB_CASE_SPACINGS[case]
    assert ssb_cases.select_ssb_case(spacing, case=case.upper()) == case
    with pytest.raises(ValueError):
        ssb_cases.select_ssb_case(2 * spacing, case=case)


@pytest.mark.parametrize(
    'spacing, case',
    [(45e3, 'auto'), (30e3, 'z')],
    ids=['scs_without_case', 'unknown_case'],
)
def test_spacing_or_letter_without_a_case_is_rejected(spacing, case):
    with pytest.raises(ValueError):
        ssb_cases.select_ssb_case(spacing, case=case)


@pytest.mark.parametrize('spacing, case', [(15e3, 'a'), (120e3, 'd'), (960e3, 'g')])
def test_auto_follows_a_spacing_with_one_case(spacing, case):
    assert ssb_cases.select_ssb_case(spacing) == case


def test_auto_at_30_khz_requires_a_center_frequency_or_shared_spectrum():
    with pytest.raises(ValueError, match='center_frequency'):
        ssb_cases.select_ssb_case(30e3)
    assert ssb_cases.select_ssb_case(30e3, shared_spectrum=True) == 'c'
    assert ssb_cases.select_ssb_case(30e3, 881e6, shared_spectrum=True) == 'c'


@pytest.mark.parametrize('case', ['b', 'd'])
def test_shared_spectrum_is_rejected_outside_cases_a_and_c(case):
    spacing = ssb_cases.SSB_CASE_SPACINGS[case]
    with pytest.raises(ValueError, match='shared_spectrum'):
        ssb_cases.select_ssb_case(spacing, shared_spectrum=True, case=case)


# %% index_ssb_symbols


def test_case_c_has_8_candidates_at_1880_mhz():
    assert len(ssb_cases.index_ssb_symbols('c', 1.88e9)) == 8
    assert len(ssb_cases.index_ssb_symbols('c', 1.88e9 - 1)) == 4


def test_unknown_case_letter_is_rejected():
    with pytest.raises(ValueError):
        ssb_cases.index_ssb_symbols('h')
