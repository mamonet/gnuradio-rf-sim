"""Tests for the numpy reference link.

Run with:  pytest -q   (from the repo root)
These cover the DSP invariants that matter: Gray-coded round trips, unit
symbol energy, the RRC Nyquist (zero-ISI) property, and — most importantly —
that the end-to-end simulated BER matches the closed-form AWGN reference.
"""

import numpy as np
import pytest

from sim.modulation import (
    get_modulation, modulate, demodulate, theoretical_ber,
)
from sim.pulse_shaping import rrc_taps
from sim.link import LinkConfig, run_link, noise_var_for_ebn0
from sim.channel import ChannelConfig

SCHEMES = ["BPSK", "QPSK", "16QAM", "64QAM"]


@pytest.mark.parametrize("name", SCHEMES)
def test_roundtrip_noiseless(name):
    mod = get_modulation(name)
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, size=4000 * mod.bits_per_symbol)
    assert np.array_equal(demodulate(modulate(bits, mod), mod), bits)


@pytest.mark.parametrize("name", SCHEMES)
def test_unit_symbol_energy(name):
    mod = get_modulation(name)
    assert np.isclose(np.mean(np.abs(mod.constellation) ** 2), 1.0)


@pytest.mark.parametrize("name", SCHEMES)
def test_gray_coding_adjacent_symbols_differ_by_one_bit(name):
    # Nearest constellation neighbours should differ in exactly one bit
    # (the defining property of Gray coding) for at least the closest pair.
    mod = get_modulation(name)
    c = mod.constellation
    k = mod.bits_per_symbol
    def bits_of(i):
        return np.array([(i >> b) & 1 for b in range(k - 1, -1, -1)])
    for i in range(len(c)):
        d = np.abs(c - c[i])
        d[i] = np.inf
        j = int(np.argmin(d))
        hamming = int(np.sum(bits_of(i) != bits_of(j)))
        assert hamming == 1


def test_rrc_is_nyquist():
    # The tx*rx RRC cascade (raised cosine) must be ~zero at non-zero symbol
    # instants and unit at the centre -> no inter-symbol interference.
    sps, span, beta = 8, 11, 0.35
    h = rrc_taps(sps, span, beta)
    rc = np.convolve(h, h)
    centre = len(rc) // 2
    assert np.isclose(rc[centre], 1.0, atol=1e-6)
    for m in range(1, span // 2):
        assert abs(rc[centre + m * sps]) < 1e-2
        assert abs(rc[centre - m * sps]) < 1e-2


def test_noise_var_formula():
    mod = get_modulation("16QAM")
    # Eb/N0 = 0 dB, k = 4  ->  N0 = 1/(k*1) = 0.25
    assert np.isclose(noise_var_for_ebn0(mod, 0.0), 0.25)


@pytest.mark.parametrize("name,ebn0", [("BPSK", 4.0), ("QPSK", 4.0),
                                       ("16QAM", 8.0), ("64QAM", 10.0)])
def test_ber_matches_theory(name, ebn0):
    mod = get_modulation(name)
    link = LinkConfig()
    ch = ChannelConfig(ebn0_db=ebn0)
    rng = np.random.default_rng(2025)
    errors, nbits = 0, 0
    while errors < 1500:
        bits = rng.integers(0, 2, size=40000 * mod.bits_per_symbol)
        r = run_link(bits, mod, link, ch, rng)
        errors += r.bit_errors
        nbits += r.rx_bits.size
    sim = errors / nbits
    theory = float(theoretical_ber(mod, ebn0))
    # Within 20% — Monte-Carlo tolerance with >=1500 errors.
    assert abs(sim - theory) / theory < 0.20, (name, sim, theory)
