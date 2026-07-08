"""Modulation / demodulation and theoretical BER.

Supports Gray-coded BPSK, QPSK, 16-QAM and 64-QAM. All constellations are
normalised to unit average symbol energy (E[|s|^2] = 1) so that Eb/N0 is
consistent across schemes and comparable to the closed-form BER references.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erfc


def _qfunc(x: np.ndarray | float) -> np.ndarray | float:
    """Gaussian Q-function, Q(x) = 0.5 * erfc(x / sqrt(2))."""
    return 0.5 * erfc(np.asarray(x, dtype=float) / np.sqrt(2.0))


# --- Gray coding helpers ---------------------------------------------------


def _gray_to_binary(g: np.ndarray) -> np.ndarray:
    """Convert Gray-coded integers to natural binary integers (vectorised)."""
    b = g.copy()
    shift = 1
    # Fold down the bits: b = g ^ (g>>1) ^ (g>>2) ...
    while (g >> shift).any():
        b ^= g >> shift
        shift += 1
    return b


def _pam_levels(bits_per_axis: int) -> np.ndarray:
    """Gray-ordered PAM amplitude levels for one QAM axis.

    Returns an array ``levels`` of length ``2**bits_per_axis`` such that
    ``levels[g]`` is the amplitude for Gray codeword ``g``. Amplitudes are the
    odd integers {..., -3, -1, 1, 3, ...} (unnormalised).
    """
    m = 2 ** bits_per_axis
    gray = np.arange(m)
    natural = _gray_to_binary(gray)
    # Natural index 0..m-1 maps to amplitudes -(m-1), ..., -1, +1, ..., (m-1)
    amp = 2 * natural - (m - 1)
    return amp.astype(float)


@dataclass(frozen=True)
class Modulation:
    """A concrete modulation scheme and its normalised constellation."""

    name: str
    bits_per_symbol: int
    constellation: np.ndarray  # complex symbols, index = integer symbol value
    # For square QAM: amplitude levels per axis (Gray-indexed); None otherwise.
    _axis_levels: np.ndarray | None = None

    @property
    def order(self) -> int:
        return 2 ** self.bits_per_symbol


def _build_qam(bits_per_symbol: int, name: str) -> Modulation:
    """Build a Gray-coded square-QAM constellation with unit average energy."""
    bits_per_axis = bits_per_symbol // 2
    levels = _pam_levels(bits_per_axis)  # Gray-indexed amplitudes per axis
    m_axis = len(levels)

    # Symbol integer = (I_gray << bits_per_axis) | Q_gray  (I is high bits).
    syms = np.zeros(2 ** bits_per_symbol, dtype=complex)
    for i_g in range(m_axis):
        for q_g in range(m_axis):
            idx = (i_g << bits_per_axis) | q_g
            syms[idx] = levels[i_g] + 1j * levels[q_g]

    # Normalise to unit average energy.
    scale = np.sqrt(np.mean(np.abs(syms) ** 2))
    syms /= scale
    return Modulation(name, bits_per_symbol, syms, _axis_levels=levels / scale)


def _build_bpsk() -> Modulation:
    # Bit 0 -> -1, bit 1 -> +1.
    return Modulation("BPSK", 1, np.array([-1.0 + 0j, 1.0 + 0j]))


def _build_qpsk() -> Modulation:
    # Gray-coded QPSK: bit pair (b1 b0) -> (I, Q), each bit selects a sign.
    # Index = (b1<<1)|b0. b1 -> I sign, b0 -> Q sign (0 -> -, 1 -> +).
    s = np.zeros(4, dtype=complex)
    for idx in range(4):
        b1 = (idx >> 1) & 1
        b0 = idx & 1
        i = 1.0 if b1 else -1.0
        q = 1.0 if b0 else -1.0
        s[idx] = (i + 1j * q) / np.sqrt(2.0)
    return Modulation("QPSK", 2, s, _axis_levels=np.array([-1.0, 1.0]) / np.sqrt(2.0))


_FACTORIES = {
    "BPSK": _build_bpsk,
    "QPSK": _build_qpsk,
    "16QAM": lambda: _build_qam(4, "16QAM"),
    "64QAM": lambda: _build_qam(6, "64QAM"),
}


def get_modulation(name: str) -> Modulation:
    key = name.upper().replace("-", "").replace("_", "")
    if key not in _FACTORIES:
        raise ValueError(
            f"Unknown modulation {name!r}; choose from {sorted(_FACTORIES)}"
        )
    return _FACTORIES[key]()


# --- Map / demap -----------------------------------------------------------


def modulate(bits: np.ndarray, mod: Modulation) -> np.ndarray:
    """Map a 1-D bit array to complex symbols. Length must be a multiple of
    ``mod.bits_per_symbol``."""
    bits = np.asarray(bits, dtype=int).ravel()
    k = mod.bits_per_symbol
    if bits.size % k != 0:
        raise ValueError(f"bit count {bits.size} not a multiple of {k}")
    groups = bits.reshape(-1, k)
    weights = 1 << np.arange(k - 1, -1, -1)  # MSB first
    idx = groups @ weights
    return mod.constellation[idx]


def demodulate(symbols: np.ndarray, mod: Modulation) -> np.ndarray:
    """Hard-decision demap: nearest constellation point, then unpack to bits."""
    symbols = np.asarray(symbols, dtype=complex).ravel()
    # Nearest-neighbour decision over the constellation.
    dists = np.abs(symbols[:, None] - mod.constellation[None, :]) ** 2
    idx = np.argmin(dists, axis=1)
    k = mod.bits_per_symbol
    bits = ((idx[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(int)
    return bits.ravel()


# --- Theoretical BER over AWGN --------------------------------------------


def theoretical_ber(mod: Modulation, ebn0_db: np.ndarray | float) -> np.ndarray:
    """Closed-form BER over AWGN vs Eb/N0 (dB) for the given modulation.

    Uses the standard Gray-coded approximations; for BPSK/QPSK the expression
    is exact.
    """
    ebn0 = 10 ** (np.asarray(ebn0_db, dtype=float) / 10.0)
    name = mod.name

    if name in ("BPSK", "QPSK"):
        # Exact for Gray-coded BPSK and QPSK.
        return _qfunc(np.sqrt(2.0 * ebn0))

    # Square M-QAM, Gray-coded (approximation, tight at moderate/high SNR).
    m = mod.order
    k = mod.bits_per_symbol
    sqrt_m = np.sqrt(m)
    arg = np.sqrt(3.0 * k / (m - 1) * ebn0)
    ber = (4.0 / k) * (1.0 - 1.0 / sqrt_m) * _qfunc(arg)
    return ber
