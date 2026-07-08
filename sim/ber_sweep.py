"""Monte-Carlo BER-vs-Eb/N0 sweep harness.

Drives :func:`sim.link.run_link` across a range of Eb/N0 values, accumulating
bit errors until either a target error count or a maximum bit budget is
reached at each point. This is the Python driver the README describes: it
builds the measured BER curve that is overlaid on the theoretical reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .channel import ChannelConfig
from .link import LinkConfig, run_link
from .modulation import Modulation, theoretical_ber


@dataclass
class SweepResult:
    ebn0_db: np.ndarray
    ber: np.ndarray            # measured
    ber_theory: np.ndarray     # closed-form reference
    bits_used: np.ndarray
    errors: np.ndarray
    modulation: str


def ber_sweep(mod: Modulation,
              ebn0_db_range,
              link: LinkConfig | None = None,
              *,
              bits_per_block: int = 20_000,
              target_errors: int = 200,
              max_bits: int = 2_000_000,
              seed: int | None = 12345,
              progress: bool = False) -> SweepResult:
    """Run a BER sweep for one modulation over ``ebn0_db_range``.

    At each Eb/N0 point, bits are streamed in blocks until ``target_errors``
    errors are collected or ``max_bits`` bits have been sent (whichever comes
    first), which keeps low-SNR points fast and high-SNR points statistically
    meaningful.
    """
    if link is None:
        link = LinkConfig()
    rng = np.random.default_rng(seed)
    ebn0_db_range = np.asarray(ebn0_db_range, dtype=float)
    k = mod.bits_per_symbol
    # Ensure whole symbols per block.
    bits_per_block = (bits_per_block // k) * k

    ber = np.zeros_like(ebn0_db_range)
    bits_used = np.zeros_like(ebn0_db_range, dtype=np.int64)
    errors = np.zeros_like(ebn0_db_range, dtype=np.int64)

    for i, ebn0 in enumerate(ebn0_db_range):
        ch = ChannelConfig(ebn0_db=float(ebn0))
        total_bits = 0
        total_err = 0
        while total_err < target_errors and total_bits < max_bits:
            bits = rng.integers(0, 2, size=bits_per_block)
            res = run_link(bits, mod, link, ch, rng)
            total_bits += res.rx_bits.size
            total_err += res.bit_errors
        ber[i] = total_err / total_bits if total_bits else np.nan
        bits_used[i] = total_bits
        errors[i] = total_err
        if progress:
            print(f"  {mod.name}  Eb/N0={ebn0:5.1f} dB  "
                  f"BER={ber[i]:.2e}  ({total_err} errs / {total_bits} bits)")

    return SweepResult(
        ebn0_db=ebn0_db_range,
        ber=ber,
        ber_theory=theoretical_ber(mod, ebn0_db_range),
        bits_used=bits_used,
        errors=errors,
        modulation=mod.name,
    )
