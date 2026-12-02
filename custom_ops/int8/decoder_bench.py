#!/usr/bin/env python3
"""Decoder-alone harness: waveform comparison and timing for one graph.

Used for the waveform gate (compare) and the decoder-level speed check
(bench) when evaluating a quantized decoder against the float fused
decoder. Session options mirror the resident configuration the
reference numbers in the README were measured with (intra_op=2,
inter_op=1, CPU arena + memory pattern off, spin-wait off, custom-op
library registered); adjust to match your own host if it differs, and
always compare graphs under identical options.

Modes:
  capture --graph G --ref-dir DIR [--lib LIB] [--real-latent F.npy]
      Save case inputs + G's outputs into DIR.
  compare --graph G --ref-dir DIR [--lib LIB] [--real-latent F.npy]
      Run G on the captured inputs; report max abs error, relative L2
      error and waveform SNR (dB) per case against the captured outputs.
  bench --graph G [--lib LIB] [--runs 5] [--real-latent F.npy]
      Median wall time over N runs on the real-latent case (or the
      first random case when no real latent is given), after 1 warmup.

Cases: an optional real latent (--real-latent, an .npy of shape
(1, T, 32) captured from actual synthesis) plus deterministic random
latents (seed 1234): T=37 s=1.0, T=116 s=0.6, T=202 s=1.4, T=255 s=1.0.
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

CASES = [(37, 1.0), (116, 0.6), (202, 1.4), (255, 1.0)]


def make_session(graph: str, lib: str | None,
                 threads: int = 2) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    if lib:
        so.register_custom_ops_library(lib)
    return ort.InferenceSession(graph, so, providers=["CPUExecutionProvider"])


def standard_cases(real_latent: str | None):
    cases = []
    if real_latent:
        x = np.load(real_latent)
        cases.append((f"real_t{x.shape[1]}", x))
    rng = np.random.default_rng(1234)
    for t, scale in CASES:
        x = (rng.standard_normal((1, t, 32)) * scale).astype(np.float32)
        cases.append((f"rand_t{t}_s{scale}", x))
    return cases


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["capture", "compare", "bench"])
    ap.add_argument("--graph", required=True)
    ap.add_argument("--lib", help="custom-op shared library (SnakeFused)")
    ap.add_argument("--ref-dir")
    ap.add_argument("--real-latent",
                    help="optional .npy (1, T, 32) captured from synthesis")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    sess = make_session(args.graph, args.lib, args.threads)
    name = sess.get_inputs()[0].name
    cases = standard_cases(args.real_latent)

    if args.mode == "capture":
        ref = Path(args.ref_dir)
        ref.mkdir(parents=True, exist_ok=True)
        for tag, x in cases:
            np.save(ref / f"in_{tag}.npy", x)
            np.save(ref / f"out_{tag}.npy", sess.run(None, {name: x})[0])
            print("captured", tag)
    elif args.mode == "compare":
        ref = Path(args.ref_dir)
        for tag, x in cases:
            expected = np.load(ref / f"out_{tag}.npy")
            got = sess.run(None, {name: x})[0]
            diff = (got - expected).astype(np.float64)
            max_abs = float(np.abs(diff).max())
            rel_l2 = float(np.linalg.norm(diff) / np.linalg.norm(expected))
            sig = float(np.sum(expected.astype(np.float64) ** 2))
            noise = float(np.sum(diff ** 2))
            snr = 10.0 * np.log10(sig / noise) if noise > 0 else float("inf")
            print(f"{tag}: max_abs={max_abs:.3e} rel_l2={rel_l2:.3e} "
                  f"snr_db={snr:.2f} shape={got.shape}")
    else:  # bench
        tag, x = cases[0]
        sess.run(None, {name: x})  # warmup
        times = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            sess.run(None, {name: x})
            times.append(time.perf_counter() - t0)
        print(f"bench {tag}: median={statistics.median(times):.2f}s "
              f"runs={[round(t, 2) for t in times]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
