"""GNU Radio implementation of the same transmit/channel/receive link.

This is the *native GNU Radio* counterpart to the numpy reference in
``sim.link``. It builds the identical chain out of stock GNU Radio blocks:

    vector source (bits) -> constellation modulator (RRC pulse shaping)
      -> channel model (AWGN, optional freq/timing offset)
      -> constellation soft decoder -> unpack -> BER

It requires a working GNU Radio install (``import gnuradio``). It is imported
lazily so the rest of the package runs on a plain Python environment; call
:func:`require_gnuradio` first for a clear error message.

Run standalone::

    python -m sim.gr_link --ebn0 8 --nbits 200000

which prints the measured BER for a QPSK link and, when possible, checks it
against :func:`sim.modulation.theoretical_ber`.
"""

from __future__ import annotations

import argparse


def require_gnuradio():
    """Import and return the GNU Radio modules, or raise a helpful error."""
    try:
        from gnuradio import gr, blocks, digital, channels, analog  # noqa
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "GNU Radio is not installed. sim.gr_link needs a GNU Radio build "
            "(e.g. `conda install -c conda-forge gnuradio`). The numpy "
            "reference in sim.link runs without it."
        ) from exc
    return gr, blocks, digital, channels, analog


def _qpsk_constellation(digital):
    """Gray-coded QPSK constellation object (unit average energy)."""
    return digital.constellation_qpsk().base()


def build_top_block(bits, ebn0_db: float, sps: int = 8, excess_bw: float = 0.35):
    """Construct (but do not run) the GNU Radio flowgraph.

    Parameters mirror :class:`sim.link.LinkConfig`. ``bits`` is a sequence of
    0/1 values. Returns ``(tb, sink)`` where running ``tb`` fills ``sink`` with
    the recovered bits.
    """
    import numpy as np
    gr, blocks, digital, channels, analog = require_gnuradio()

    const = _qpsk_constellation(digital)
    bits_per_sym = int(np.log2(const.arity()))

    # Noise voltage for the channel model from the target Eb/N0.
    # Es = 1 (unit-energy constellation); Eb = Es / bits_per_sym.
    ebn0 = 10 ** (ebn0_db / 10.0)
    # Channel Model noise_voltage is the std-dev of complex noise added at the
    # sample rate; with matched filtering the decision-point Eb/N0 follows.
    noise_voltage = np.sqrt(1.0 / (bits_per_sym * ebn0) * sps)

    class LinkTB(gr.top_block):
        def __init__(self):
            gr.top_block.__init__(self, "rf_link")
            src = blocks.vector_source_b(
                [int(b) for b in bits], repeat=False)
            # Pack bits (1 bit/byte) into the modulator's expected format.
            mod = digital.generic_mod(
                constellation=const,
                differential=False,
                samples_per_symbol=sps,
                pre_diff_code=True,
                excess_bw=excess_bw,
                verbose=False,
                log=False,
            )
            chan = channels.channel_model(
                noise_voltage=float(noise_voltage),
                frequency_offset=0.0,
                epsilon=1.0,
                taps=[1.0 + 0j],
                noise_seed=0,
                block_tags=False,
            )
            demod = digital.generic_demod(
                constellation=const,
                differential=False,
                samples_per_symbol=sps,
                pre_diff_code=True,
                excess_bw=excess_bw,
                verbose=False,
                log=False,
            )
            self.sink = blocks.vector_sink_b()
            self.connect(src, mod, chan, demod, self.sink)

    tb = LinkTB()
    return tb, tb.sink


def run(ebn0_db: float = 8.0, nbits: int = 200_000, sps: int = 8,
        excess_bw: float = 0.35, seed: int = 0):
    """Run the GNU Radio QPSK link and return the measured BER."""
    import numpy as np
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=nbits).astype(np.uint8)

    tb, sink = build_top_block(bits, ebn0_db, sps=sps, excess_bw=excess_bw)
    tb.run()
    rx = np.array(sink.data(), dtype=np.uint8)

    # generic_mod/demod introduce a filter/decision latency; align by
    # cross-correlating a prefix to find the integer bit offset.
    n = min(len(rx), len(bits))
    offset = _find_offset(bits[:2000], rx[:4000])
    a = bits[: n - offset]
    b = rx[offset: offset + len(a)]
    m = min(len(a), len(b))
    errors = int(np.sum(a[:m] != b[:m]))
    return errors / m, errors, m


def _find_offset(tx_prefix, rx_prefix):
    """Best integer alignment offset via bit-agreement search."""
    import numpy as np
    tx = np.asarray(tx_prefix, dtype=int) * 2 - 1
    rx = np.asarray(rx_prefix, dtype=int) * 2 - 1
    best_off, best_score = 0, -1
    for off in range(0, len(rx) - len(tx)):
        score = int(np.dot(tx, rx[off:off + len(tx)]))
        if score > best_score:
            best_score, best_off = score, off
    return best_off


def main(argv=None):
    p = argparse.ArgumentParser(description="GNU Radio QPSK link BER")
    p.add_argument("--ebn0", type=float, default=8.0, help="Eb/N0 in dB")
    p.add_argument("--nbits", type=int, default=200_000)
    p.add_argument("--sps", type=int, default=8)
    p.add_argument("--excess-bw", type=float, default=0.35)
    args = p.parse_args(argv)

    ber, errors, total = run(args.ebn0, args.nbits, args.sps, args.excess_bw)
    print(f"GNU Radio QPSK  Eb/N0={args.ebn0} dB  "
          f"BER={ber:.3e}  ({errors} errors / {total} bits)")
    try:
        from .modulation import get_modulation, theoretical_ber
        th = float(theoretical_ber(get_modulation("QPSK"), args.ebn0))
        print(f"theoretical QPSK BER = {th:.3e}")
    except Exception:
        pass


if __name__ == "__main__":
    main()
