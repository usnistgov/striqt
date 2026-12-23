"""5G NR cell search cases for the candidate SS/PBCH blocks (SSBs) of a half-frame.

The case of an SSB is selected by the subcarrier spacing and the operating band
(3GPP TS 38.213 §4.1, TS 38.101-1 Table 5.4.3.3-1).

References:
    3GPP TS 38.213, "NR; Physical layer procedures for control".
    3GPP TS 38.101-1, "NR; User Equipment (UE) radio transmission and reception;
    Part 1: Range 1 Standalone".
"""

from __future__ import annotations as __

from math import isclose

SSB_CASE_SPACINGS: dict[str, float] = {
    'a': 15e3,
    'b': 30e3,
    'c': 30e3,
    'd': 120e3,
    'e': 240e3,
    'f': 480e3,
    'g': 960e3,
}
"""the SSB subcarrier spacing (in Hz) of each cell search case (3GPP TS 38.213 §4.1)"""

# 3GPP TS 38.101-1 V20.1.0 Table 5.4.3.3-1 has a 30 kHz case C entry for each band
# in SSB_CASE_C_BANDS. Table 5.2-1 of that document gives the edges of each band.
# Table 5.2-1 lists each band in SSB_CASE_C_BANDS as unpaired (TDD).
SSB_CASE_C_BANDS: dict[str, tuple[float, float]] = {
    'n34': (2010e6, 2025e6),
    'n38': (2570e6, 2620e6),
    'n39': (1880e6, 1920e6),
    'n40': (2300e6, 2400e6),
    'n41': (2496e6, 2690e6),
    'n46': (5150e6, 5925e6),
    'n48': (3550e6, 3700e6),
    'n50': (1432e6, 1517e6),
    'n53': (2483.5e6, 2495e6),
    'n77': (3300e6, 4200e6),
    'n78': (3300e6, 3800e6),
    'n79': (4400e6, 5000e6),
    'n90': (2496e6, 2690e6),
    'n96': (5925e6, 7125e6),
    'n101': (1900e6, 1910e6),
    'n102': (5925e6, 6425e6),
    'n104': (6425e6, 7125e6),
}
"""the lower and upper edge (in Hz) of each operating band with SSB case C"""

SHARED_SPECTRUM_CASES = ('a', 'c')


def in_case_c_band(center_frequency: float) -> bool:
    """return whether `center_frequency` (in Hz) is inside a band with SSB case C.

    The edges of each band in `SSB_CASE_C_BANDS` are inside the band.
    """
    return any(lo <= center_frequency <= hi for lo, hi in SSB_CASE_C_BANDS.values())


def select_ssb_case(
    subcarrier_spacing: float,
    center_frequency: float | None = None,
    shared_spectrum: bool = False,
    case: str = 'auto',
) -> str:
    """return the letter of the cell search case of an SSB (3GPP TS 38.213 §4.1).

    A `case` of ``'auto'`` selects the case by `subcarrier_spacing`. The 30 kHz
    spacing has 2 cases, selected by 3 rules in order:

    - `shared_spectrum` is True: case C
    - `center_frequency` is inside a band of `SSB_CASE_C_BANDS`: case C
    - otherwise: case B

    The second rule selects case C at a `center_frequency` that a case C band shares
    with a band that has only a 15 kHz SSB entry.

    Args:
        subcarrier_spacing: the SSB subcarrier spacing (in Hz), within a relative
            1e-9 of one of the 6 values in `SSB_CASE_SPACINGS`
        center_frequency: the carrier frequency (in Hz); None is valid except for
            ``'auto'`` at 30 kHz with `shared_spectrum` False
        shared_spectrum: True for operation with shared spectrum channel access,
            which has candidate SSBs only in case A or C
        case: ``'auto'``, or a letter from ``'a'`` to ``'g'``, uppercase or lowercase

    Returns:
        the case letter in lowercase

    Raises:
        ValueError: if `case` is not ``'auto'`` or a case letter, if the spacing of
            a case letter is not `subcarrier_spacing`, if `subcarrier_spacing` has no
            case, if `center_frequency` is None where a rule reads it, or if
            `shared_spectrum` is True for a case other than A or C

    References:
        3GPP TS 38.213, "NR; Physical layer procedures for control", §4.1.
        3GPP TS 38.101-1, "NR; User Equipment (UE) radio transmission and
        reception; Part 1: Range 1 Standalone", Table 5.4.3.3-1.
    """
    scs_khz = subcarrier_spacing / 1e3
    case = case.lower()

    if case == 'auto':
        letters = [
            letter
            for letter, spacing in SSB_CASE_SPACINGS.items()
            if isclose(subcarrier_spacing, spacing)
        ]
        if len(letters) == 0:
            raise ValueError(
                f'standard cell search parameters do not exist for SCS {scs_khz:g} kHz'
            )
        elif len(letters) == 1:
            case = letters[0]
        elif shared_spectrum:
            case = 'c'
        elif center_frequency is None:
            raise ValueError(
                'choose case "b" or "c" for 30 kHz subcarrier spacing, or pass '
                'center_frequency to select the case by operating band'
            )
        elif in_case_c_band(center_frequency):
            case = 'c'
        else:
            case = 'b'
    elif case not in SSB_CASE_SPACINGS:
        raise ValueError(
            f'the SSB case must be "auto" or one of the letters "a" through "g", '
            f'not {case!r}'
        )
    elif not isclose(subcarrier_spacing, SSB_CASE_SPACINGS[case]):
        raise ValueError(
            f'SSB case {case!r} has a subcarrier spacing of '
            f'{SSB_CASE_SPACINGS[case] / 1e3:g} kHz, not {scs_khz:g} kHz'
        )

    if shared_spectrum and case not in SHARED_SPECTRUM_CASES:
        raise ValueError(f'shared_spectrum unsupported by cell search case {case}')

    return case


def index_ssb_symbols(
    case: str,
    center_frequency: float | None = None,
    shared_spectrum: bool = False,
) -> tuple[int, ...]:
    """return the first OFDM symbol index of each candidate SSB in a half-frame.

    The number of indexes is selected by `case`, `center_frequency`, and
    `shared_spectrum` (3GPP TS 38.213 §4.1):

    - case A or B: 4 at or below 3 GHz, and 8 above
    - case C: 4 below 1.88 GHz, and 8 at or above
    - case A with `shared_spectrum` True: 10
    - case C with `shared_spectrum` True: 20
    - cases D through G: 64

    Args:
        case: the lowercase case letter, as returned by `select_ssb_case`
        center_frequency: the carrier frequency (in Hz); None selects the number of
            indexes for a frequency above 3 GHz
        shared_spectrum: True selects the candidate SSBs for operation with shared
            spectrum channel access in case A or C

    Returns:
        the OFDM symbol indexes counted from the start of the half-frame, in
        ascending order

    Raises:
        ValueError: if `case` is not a lowercase letter from ``'a'`` to ``'g'``

    References:
        3GPP TS 38.213, "NR; Physical layer procedures for control", §4.1.
    """
    n_values: range | list[int]

    if case == 'a':
        offsets = [2, 8]
        period = 14
        if shared_spectrum:
            n_values = range(5)
        elif center_frequency is None or center_frequency > 3e9:
            n_values = range(4)
        else:
            n_values = range(2)
    elif case == 'b':
        offsets = [4, 8, 16, 20]
        period = 28
        if center_frequency is None or center_frequency > 3e9:
            n_values = range(2)
        else:
            n_values = range(1)
    elif case == 'c':
        offsets = [2, 8]
        period = 14
        if shared_spectrum:
            n_values = range(10)
        # TS 38.213 §4.1 sets the threshold at 1.88 GHz for unpaired spectrum and at
        # 3 GHz for paired spectrum. Each band in SSB_CASE_C_BANDS is unpaired.
        elif center_frequency is None or center_frequency >= 1.88e9:
            n_values = range(4)
        else:
            n_values = range(2)
    elif case == 'd':
        offsets = [4, 8, 16, 20]
        period = 28
        # TS 38.213 §4.1 skips n = 4, 9, 14 so that L_max = 64
        n_values = [n for n in range(19) if n % 5 != 4]
    elif case == 'e':
        offsets = [8, 12, 16, 20, 32, 36, 40, 44]
        period = 56
        # TS 38.213 §4.1 skips n = 4 so that L_max = 64
        n_values = [n for n in range(9) if n != 4]
    elif case in ('f', 'g'):
        offsets = [2, 9]
        period = 14
        n_values = range(32)
    else:
        raise ValueError(f'the SSB case must be a letter "a" through "g", not {case!r}')

    return tuple(offset + period * n for n in n_values for offset in offsets)
