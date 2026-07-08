"""Plotting: BER-vs-Eb/N0 curves, constellation, and power spectral density.

These produce the three inspection outputs the README calls for. All figures
are returned so callers can show or save them; ``analysis.py`` uses these to
write the screenshots.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

import matplotlib
matplotlib.use("Agg")  # headless-safe; callers may override before importing
import matplotlib.pyplot as plt  # noqa: E402

from .ber_sweep import SweepResult

# A small colourblind-friendly palette used consistently across figures.
_PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]


def plot_ber(results, ax=None, title="BER vs Eb/N0 over AWGN"):
    """Overlay measured (markers) and theoretical (lines) BER curves.

    ``results`` is a single :class:`SweepResult` or a list of them.
    """
    if isinstance(results, SweepResult):
        results = [results]
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 5.5))

    for i, r in enumerate(results):
        color = _PALETTE[i % len(_PALETTE)]
        ax.semilogy(r.ebn0_db, r.ber_theory, "-", color=color, linewidth=1.8,
                    label=f"{r.modulation} theory")
        # Only plot measured points that actually accrued errors.
        mask = r.errors > 0
        ax.semilogy(r.ebn0_db[mask], r.ber[mask], "o", color=color,
                    markersize=6, markerfacecolor="white",
                    markeredgewidth=1.6, label=f"{r.modulation} simulated")

    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Bit error rate")
    ax.set_title(title)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.set_ylim(1e-6, 1.0)
    ax.legend(ncol=2, fontsize=9, framealpha=0.9)
    return ax.figure


def plot_constellation(rx_symbols, mod=None, ax=None, ebn0_db=None):
    """Scatter of received symbols with the ideal points overlaid."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5.5))
    rx = np.asarray(rx_symbols)
    ax.plot(rx.real, rx.imag, ".", color=_PALETTE[0], markersize=2.5,
            alpha=0.35, label="received")
    if mod is not None:
        c = mod.constellation
        ax.plot(c.real, c.imag, "x", color=_PALETTE[1], markersize=9,
                markeredgewidth=2.2, label="ideal")
    lim = 1.6 * np.max(np.abs(mod.constellation)) if mod is not None \
        else 1.2 * np.max(np.abs(rx))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axhline(0, color="gray", linewidth=0.6)
    ax.axvline(0, color="gray", linewidth=0.6)
    ax.grid(True, linestyle=":", alpha=0.5)
    name = mod.name if mod is not None else ""
    title = f"{name} constellation"
    if ebn0_db is not None:
        title += f"  (Eb/N0 = {ebn0_db:g} dB)"
    ax.set_title(title)
    ax.set_xlabel("In-phase")
    ax.set_ylabel("Quadrature")
    ax.legend(loc="upper right", fontsize=9)
    return ax.figure


def plot_psd(waveform, sps=8, ax=None, title="Transmit power spectral density"):
    """Welch PSD of the oversampled transmit waveform (fs = sps, symbol
    rate = 1)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 5.0))
    f, pxx = signal.welch(waveform, fs=float(sps), nperseg=1024,
                          return_onesided=False, detrend=False)
    order = np.argsort(f)
    f, pxx = f[order], pxx[order]
    pxx_db = 10 * np.log10(pxx / np.max(pxx))
    ax.plot(f, pxx_db, color=_PALETTE[0], linewidth=1.4)
    ax.set_xlabel("Frequency (× symbol rate)")
    ax.set_ylabel("PSD (dB, normalised)")
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_ylim(-80, 5)
    return ax.figure
