#!/usr/bin/env python3
"""Interleaved A/B decoder bench: alternate A and B run by run so that
slow drift in machine load hits both graphs equally.

Usage: decoder_bench_ab.py GRAPH_A GRAPH_B [RUNS] [--lib LIB]
Reports per-graph medians and the B/A ratio on the first standard case
from decoder_bench.standard_cases — pass --real-latent with a captured
real latent (e.g. T=202) for the headline comparison; without it the
first random case (T=37) is used.
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decoder_bench import make_session, standard_cases  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("graph_a")
    ap.add_argument("graph_b")
    ap.add_argument("runs", nargs="?", type=int, default=3)
    ap.add_argument("--lib", help="custom-op shared library (SnakeFused)")
    ap.add_argument("--real-latent",
                    help="optional .npy (1, T, 32) captured from synthesis")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    sa = make_session(args.graph_a, args.lib, args.threads)
    sb = make_session(args.graph_b, args.lib, args.threads)
    name = sa.get_inputs()[0].name
    _, x = standard_cases(args.real_latent)[0]
    sa.run(None, {name: x})
    sb.run(None, {name: x})
    ta, tb = [], []
    for i in range(args.runs):
        t0 = time.perf_counter()
        sa.run(None, {name: x})
        ta.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        sb.run(None, {name: x})
        tb.append(time.perf_counter() - t0)
        print(f"round {i + 1}: A={ta[-1]:.2f}s B={tb[-1]:.2f}s", flush=True)
    ma, mb = statistics.median(ta), statistics.median(tb)
    print(f"A median={ma:.2f}s runs={[round(t, 2) for t in ta]}")
    print(f"B median={mb:.2f}s runs={[round(t, 2) for t in tb]}")
    print(f"B/A = {mb / ma:.3f} ({(mb / ma - 1) * 100:+.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
