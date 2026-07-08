"""Link-level RF simulator (numpy/scipy reference implementation).

A dependency-light mirror of the GNU Radio transmit-through-receive chain
described in the project README: bit source -> modulator -> RRC pulse shaping
-> channel (AWGN / CFO / flat fading) -> matched filter -> demodulator -> BER.

The same signal-processing stages exist as GNU Radio blocks in
``flowgraphs/rf_link.grc`` and ``sim/gr_link.py``; this package lets the whole
chain run, sweep, and plot on a plain Python install so results are
reproducible without a GNU Radio build.
"""

from .modulation import (
    Modulation,
    get_modulation,
    modulate,
    demodulate,
    theoretical_ber,
)

__all__ = [
    "Modulation",
    "get_modulation",
    "modulate",
    "demodulate",
    "theoretical_ber",
]
