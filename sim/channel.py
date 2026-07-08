"""Channel impairments: AWGN, carrier frequency/phase offset, flat fading.

The AWGN routine adds noise at the sample rate. The variance is supplied by
the link (which calibrates it from the measured post-matched-filter gain), so
that the decision-point Eb/N0 matches the requested value regardless of the
pulse-shaping filter normalisation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ChannelConfig:
    """Configuration for the composite channel."""

    ebn0_db: float
    # Carrier frequency offset in cycles per sample (0 disables).
    freq_offset: float = 0.0
    # Fixed carrier phase offset in radians.
    phase_offset: float = 0.0
    # Rayleigh flat-fading: if True, multiply by one complex-Gaussian gain
    # (frequency-flat, block fading over the whole waveform).
    flat_fading: bool = False


def add_awgn(waveform: np.ndarray, noise_var: float,
             rng: np.random.Generator) -> np.ndarray:
    """Add complex AWGN with total variance ``noise_var`` per sample."""
    sigma = np.sqrt(noise_var / 2.0)
    noise = sigma * (rng.standard_normal(waveform.shape)
                     + 1j * rng.standard_normal(waveform.shape))
    return waveform + noise


def apply_cfo(waveform: np.ndarray, freq_offset: float,
              phase_offset: float) -> np.ndarray:
    """Apply carrier frequency and phase offset."""
    if freq_offset == 0.0 and phase_offset == 0.0:
        return waveform
    n = np.arange(len(waveform))
    return waveform * np.exp(1j * (2.0 * np.pi * freq_offset * n + phase_offset))


def apply_flat_fading(waveform: np.ndarray,
                      rng: np.random.Generator) -> tuple[np.ndarray, complex]:
    """Apply one Rayleigh complex gain (unit average power). Returns the faded
    waveform and the gain (so the receiver can equalise it)."""
    gain = (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2.0)
    return waveform * gain, gain
