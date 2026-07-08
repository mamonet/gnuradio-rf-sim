"""Command-line entry point: run sweeps and write the screenshots.

    python -m sim.analysis --all              # BER sweep + constellation + PSD
    python -m sim.analysis --ber              # just the BER curve
    python -m sim.analysis --constellation 16QAM --ebn0 18
    python -m sim.analysis --psd QPSK

Figures are written to ``screenshots/`` by default.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from .ber_sweep import ber_sweep
from .channel import ChannelConfig
from .link import LinkConfig, run_link
from .modulation import get_modulation
from . import plots

_DEFAULT_SCHEMES = ["BPSK", "QPSK", "16QAM", "64QAM"]
_SCREENSHOT_DIR = os.path.join(os.path.dirname(__file__), "..", "screenshots")


def _outdir(path: str | None) -> str:
    d = path or _SCREENSHOT_DIR
    os.makedirs(d, exist_ok=True)
    return d


def run_ber(schemes, outdir, link, *, progress=True, **sweep_kw):
    results = []
    for name in schemes:
        mod = get_modulation(name)
        print(f"Sweeping {mod.name} ...")
        results.append(ber_sweep(mod, np.arange(0, 13), link=link,
                                 progress=progress, **sweep_kw))
    fig = plots.plot_ber(results)
    path = os.path.join(outdir, "ber_curve.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"wrote {path}")
    return results


def run_constellation(scheme, ebn0_db, outdir, link):
    mod = get_modulation(scheme)
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2, size=8000 * mod.bits_per_symbol)
    ch = ChannelConfig(ebn0_db=ebn0_db)
    res = run_link(bits, mod, link, ch, rng)
    fig = plots.plot_constellation(res.rx_symbols, mod, ebn0_db=ebn0_db)
    path = os.path.join(outdir, "constellation.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"wrote {path}")


def run_psd(scheme, outdir, link):
    mod = get_modulation(scheme)
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, size=4000 * mod.bits_per_symbol)
    ch = ChannelConfig(ebn0_db=100.0)  # essentially noise-free for a clean PSD
    res = run_link(bits, mod, link, ch, rng)
    fig = plots.plot_psd(res.tx_waveform, sps=link.sps,
                         title=f"{mod.name} transmit PSD "
                               f"(RRC β={link.beta}, sps={link.sps})")
    path = os.path.join(outdir, "psd.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"wrote {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description="RF link simulator analysis")
    p.add_argument("--all", action="store_true",
                   help="produce BER curve, constellation and PSD")
    p.add_argument("--ber", action="store_true", help="BER-vs-Eb/N0 sweep")
    p.add_argument("--constellation", nargs="?", const="16QAM",
                   metavar="SCHEME", help="constellation for SCHEME")
    p.add_argument("--psd", nargs="?", const="QPSK", metavar="SCHEME",
                   help="transmit PSD for SCHEME")
    p.add_argument("--ebn0", type=float, default=18.0,
                   help="Eb/N0 (dB) for the constellation plot")
    p.add_argument("--sps", type=int, default=8)
    p.add_argument("--span", type=int, default=11)
    p.add_argument("--beta", type=float, default=0.35)
    p.add_argument("--outdir", default=None)
    p.add_argument("--quick", action="store_true",
                   help="faster, noisier sweep (fewer bits)")
    args = p.parse_args(argv)

    link = LinkConfig(sps=args.sps, span=args.span, beta=args.beta)
    outdir = _outdir(args.outdir)
    sweep_kw = dict(target_errors=80, max_bits=400_000) if args.quick else {}

    did_something = False
    if args.all or args.ber:
        run_ber(_DEFAULT_SCHEMES, outdir, link, **sweep_kw)
        did_something = True
    if args.all or args.constellation is not None:
        scheme = args.constellation if isinstance(args.constellation, str) \
            else "16QAM"
        run_constellation(scheme, args.ebn0, outdir, link)
        did_something = True
    if args.all or args.psd is not None:
        scheme = args.psd if isinstance(args.psd, str) else "QPSK"
        run_psd(scheme, outdir, link)
        did_something = True

    if not did_something:
        p.print_help()


if __name__ == "__main__":
    main()
