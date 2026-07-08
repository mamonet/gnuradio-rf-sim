"""End-to-end baseband link: the numpy mirror of the GNU Radio flowgraph.

    bits -> modulate -> RRC shape -> channel(AWGN/CFO/fading) -> matched
    filter -> symbol timing -> demodulate -> bits

Because both the transmit and receive RRC filters are normalised to unit
energy, the raised-cosine cascade has unit peak gain and zero inter-symbol
interference at the symbol instants. The decision statistic is therefore
``s[k] + w`` with ``w`` complex-Gaussian of variance ``N0 = 1/(k*Eb/N0)``,
so the simulated BER lands on the closed-form AWGN reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .channel import ChannelConfig, add_awgn, apply_cfo, apply_flat_fading
from .modulation import Modulation, demodulate, modulate
from .pulse_shaping import matched_filter, pulse_shape, rrc_taps


@dataclass
class LinkConfig:
    """Physical-layer configuration shared by transmit and receive."""

    sps: int = 8          # samples per symbol
    span: int = 11        # RRC filter span in symbols
    beta: float = 0.35    # RRC roll-off


@dataclass
class LinkResult:
    """Everything a caller might want to inspect from one link run."""

    tx_bits: np.ndarray
    rx_bits: np.ndarray
    tx_symbols: np.ndarray
    rx_symbols: np.ndarray          # post matched-filter, symbol-sampled
    tx_waveform: np.ndarray         # oversampled transmit signal
    bit_errors: int
    ber: float
    extras: dict = field(default_factory=dict)


def noise_var_for_ebn0(mod: Modulation, ebn0_db: float) -> float:
    """Per-sample complex-AWGN variance giving the requested decision Eb/N0.

    With unit-energy RRC filters the matched-filter output at the symbol
    instant is ``s[k] + w`` where ``var(w) = N0``. Since Es = 1 and
    Eb = Es / k, we have Eb/N0 = 1 / (k * N0), hence N0 = 1 / (k * Eb/N0).
    """
    ebn0 = 10 ** (ebn0_db / 10.0)
    return 1.0 / (mod.bits_per_symbol * ebn0)


def run_link(bits: np.ndarray, mod: Modulation, link: LinkConfig,
             channel: ChannelConfig,
             rng: np.random.Generator | None = None) -> LinkResult:
    """Run the full transmit/channel/receive chain on one bit block."""
    if rng is None:
        rng = np.random.default_rng()
    bits = np.asarray(bits, dtype=int).ravel()

    taps = rrc_taps(link.sps, link.span, link.beta)
    delay = len(taps) - 1  # combined delay of the tx+rx RRC cascade

    # --- Transmit ---
    tx_symbols = modulate(bits, mod)
    tx_waveform = pulse_shape(tx_symbols, taps, link.sps)

    # --- Channel ---
    rx_waveform = tx_waveform
    fading_gain = 1.0 + 0j
    if channel.flat_fading:
        rx_waveform, fading_gain = apply_flat_fading(rx_waveform, rng)
    rx_waveform = apply_cfo(rx_waveform, channel.freq_offset,
                            channel.phase_offset)
    noise_var = noise_var_for_ebn0(mod, channel.ebn0_db)
    rx_waveform = add_awgn(rx_waveform, noise_var, rng)

    # --- Receive ---
    mf = matched_filter(rx_waveform, taps)
    # Sample at the symbol instants (account for the cascade delay).
    n_sym = len(tx_symbols)
    idx = delay + np.arange(n_sym) * link.sps
    rx_symbols = mf[idx]

    # Coherent equalisation of the known flat-fading gain (perfect CSI).
    if channel.flat_fading:
        rx_symbols = rx_symbols / fading_gain

    rx_bits = demodulate(rx_symbols, mod)
    bit_errors = int(np.sum(rx_bits != bits[: rx_bits.size]))
    ber = bit_errors / rx_bits.size

    return LinkResult(
        tx_bits=bits,
        rx_bits=rx_bits,
        tx_symbols=tx_symbols,
        rx_symbols=rx_symbols,
        tx_waveform=tx_waveform,
        bit_errors=bit_errors,
        ber=ber,
        extras={"noise_var": noise_var, "fading_gain": fading_gain},
    )
