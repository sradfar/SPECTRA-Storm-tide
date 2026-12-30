"""
m2_phasor.py
============
Time-varying M2 tidal phasor for the PACT-style emulator.

For any UTC time `t`, returns the universal M2 phasor:
    M2_sin(t) = sin(omega_M2 * t)
    M2_cos(t) = cos(omega_M2 * t)
where omega_M2 = 2*pi / 12.4206 hours (M2 lunar semi-diurnal period).

This phasor is the same for every gauge at a given UTC time — it tells
the model where in the M2 cycle "now" is. Combined with per-gauge static
M2 amplitude and phase from gauge_metadata.npz, the model has all the
tidal context it needs.

REFERENCE EPOCH: 1970-01-01 00:00:00 UTC (Unix epoch).
The choice is arbitrary as long as it is consistent across all training,
validation, and inference data. This module fixes it so callers don't
need to track it.

Usage
-----
    from spectra.m2_phasor import m2_phasor

    # single timestamp
    s, c = m2_phasor(np.datetime64('2012-10-29T18:00:00'))

    # array of timestamps (vectorized)
    times = np.arange(np.datetime64('1979-11-01T00'),
                      np.datetime64('1979-11-02T00'),
                      np.timedelta64(1, 'h'))
    s, c = m2_phasor(times)        # both arrays, same shape as `times`
"""

import numpy as np
from datetime import datetime

# =============================================================================
# CONSTANTS
# =============================================================================
M2_PERIOD_HOURS = 12.4206                          # M2 lunar semi-diurnal period
OMEGA_M2        = 2.0 * np.pi / M2_PERIOD_HOURS    # rad / hour

# Reference epoch — fixes the absolute phase origin so the phasor is
# reproducible across runs. Any constant works; Unix epoch is the cleanest.
REF_EPOCH       = np.datetime64('1970-01-01T00:00:00')


# =============================================================================
# CORE FUNCTION
# =============================================================================
def m2_phasor(t_utc):
    """
    Compute the M2 tidal phasor at one or more UTC times.

    Parameters
    ----------
    t_utc : datetime, np.datetime64, or array-like of these
        UTC timestamp(s). Any datetime64 resolution is accepted
        (the function converts internally to hours since REF_EPOCH).

    Returns
    -------
    M2_sin, M2_cos : ndarray (or scalar) of float64
        Same shape as `t_utc`. Values in [-1, 1].
    """
    # Normalize input to np.datetime64 array with hour resolution arithmetic
    t = np.asarray(t_utc)
    if t.dtype.kind != 'M':                        # not datetime64
        # Try converting Python datetime objects
        if t.ndim == 0:
            t = np.datetime64(t.item())
        else:
            t = np.array([np.datetime64(x) for x in t.ravel()]).reshape(t.shape)

    # Hours since reference epoch (float64 for numerical safety over 50+ years)
    delta_sec = (t - REF_EPOCH) / np.timedelta64(1, 's')
    t_hours   = delta_sec.astype(np.float64) / 3600.0

    phase = OMEGA_M2 * t_hours
    return np.sin(phase), np.cos(phase)


def m2_phasor_from_hours(t_hours):
    """
    Same as m2_phasor() but takes a float number of hours since REF_EPOCH
    directly. Useful inside the inner training loop where you precomputed
    sample times as floats.

    Parameters
    ----------
    t_hours : float or ndarray
        Hours since 1970-01-01 00:00:00 UTC.

    Returns
    -------
    M2_sin, M2_cos : same shape as input
    """
    phase = OMEGA_M2 * np.asarray(t_hours, dtype=np.float64)
    return np.sin(phase), np.cos(phase)


# =============================================================================
# SELF-TEST
# =============================================================================
if __name__ == '__main__':
    print(f'M2 period           : {M2_PERIOD_HOURS} hours')
    print(f'omega_M2            : {OMEGA_M2:.8f} rad/hour')
    print(f'Reference epoch     : {REF_EPOCH}')
    print()

    # Phasor at known landmark times
    landmarks = [
        '1979-11-01T00:00:00',
        '2012-10-29T18:00:00',   # Sandy peak surge ~hour
        '2015-03-31T23:00:00',
    ]
    print(f'{"UTC time":<22s}{"M2_sin":>12s}{"M2_cos":>12s}{"phase_deg":>12s}')
    print('-' * 58)
    for t_str in landmarks:
        t = np.datetime64(t_str)
        s, c = m2_phasor(t)
        phase_deg = np.degrees(np.arctan2(s, c)) % 360
        print(f'{t_str:<22s}{s:>12.4f}{c:>12.4f}{phase_deg:>12.2f}')

    # Vectorized check
    times = np.arange(np.datetime64('1979-11-01T00'),
                      np.datetime64('1979-11-02T00'),
                      np.timedelta64(1, 'h'))
    s, c = m2_phasor(times)
    print(f'\nVectorized 24-hour test: shape={s.shape}, '
          f's range=[{s.min():.3f}, {s.max():.3f}], '
          f's^2+c^2 ~ {(s**2 + c**2).mean():.6f}  (should be 1)')

    # Hour-based fast path consistency check
    t_hours = (times - REF_EPOCH) / np.timedelta64(1, 'h')
    s2, c2  = m2_phasor_from_hours(t_hours)
    assert np.allclose(s, s2) and np.allclose(c, c2), 'inconsistency!'
    print('Both APIs agree.')
