"""Root-raised-cosine pulse shaping and matched filtering."""

from __future__ import annotations

import numpy as np


def rrc_taps(sps: int, span: int, beta: float) -> np.ndarray:
    """Root-raised-cosine filter taps.

    Parameters
    ----------
    sps   : samples per symbol (oversampling factor).
    span  : filter length in symbols (one-sided reach is span/2).
    beta  : roll-off factor in [0, 1].

    The taps are normalised to unit energy (sum of squares = 1), so that a
    transmit/receive RRC pair forms a unit-gain Nyquist (raised-cosine)
    response at the symbol sampling instants.
    """
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be in [0, 1]")
    n = span * sps
    if n % 2 == 0:
        n += 1  # odd length -> a well-defined centre tap
    t = (np.arange(n) - (n - 1) / 2.0) / sps  # time in symbol periods
    taps = np.zeros(n, dtype=float)

    for i, ti in enumerate(t):
        if np.isclose(ti, 0.0):
            taps[i] = 1.0 - beta + 4.0 * beta / np.pi
        elif beta > 0 and np.isclose(abs(ti), 1.0 / (4.0 * beta)):
            # Removable singularity at t = ±1/(4 beta).
            a = (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
            b = (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
            taps[i] = beta / np.sqrt(2.0) * (a + b)
        else:
            num = np.sin(np.pi * ti * (1.0 - beta)) + \
                4.0 * beta * ti * np.cos(np.pi * ti * (1.0 + beta))
            den = np.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            taps[i] = num / den

    taps /= np.sqrt(np.sum(taps ** 2))
    return taps


def upsample(symbols: np.ndarray, sps: int) -> np.ndarray:
    """Insert ``sps-1`` zeros between symbols."""
    out = np.zeros(len(symbols) * sps, dtype=complex)
    out[::sps] = symbols
    return out


def pulse_shape(symbols: np.ndarray, taps: np.ndarray, sps: int) -> np.ndarray:
    """Upsample then RRC filter to produce the transmit waveform."""
    return np.convolve(upsample(symbols, sps), taps)


def matched_filter(waveform: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Apply the receive matched filter (same RRC taps)."""
    return np.convolve(waveform, taps)
