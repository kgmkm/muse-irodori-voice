#!/usr/bin/env python3
"""Capture real decoder-input latents for static-quantization calibration.

Static (QDQ) quantization needs calibration data that looks like what
the decoder actually receives at inference time. Random latents are a
poor substitute: in our measurements the calibration set changed the
outcome more than any other choice (see README, "calibration matters").

This module is the capture mechanism, extracted so it can wrap any
session object with a ``run`` method — including the ``sessions['dec']``
entry built by ``scripts/infer_onnx.py``'s ``load_sessions``. It records
every feed for the decoder's latent input while you run your normal
synthesis over a set of representative sentences, and saves the latents
incrementally as ``latent_NNN.npy`` files (the layout quantize_static.py
expects), so a crash or OOM mid-run does not lose what was captured.

Usage sketch (inside your own driver, next to infer_onnx.py):

    import sys
    sys.path.insert(0, "custom_ops/int8")
    from capture_latents import CaptureProxy, LatentSink

    sessions, _ = load_sessions(models_dir)
    sink = LatentSink("calibration_latents")
    sessions["dec"] = CaptureProxy(sessions["dec"], sink)
    for text in representative_sentences:
        synthesize_one(sessions, text)   # your usual synthesis path
    sink.flush()
    print("captured", sink.count, "latents")

Start SMALL: a few short latents first (our adopted graph used 3
latents of T=37). Calibration holds every intermediate activation of
the augmented model in memory, and larger latent sets ran out of
memory in our environment (peak RSS above 3.5 GB). Grow the set only
while re-measuring with the gates in the README.
"""
from pathlib import Path

import numpy as np


class LatentSink:
    """Collects latents and flushes them to latent_NNN.npy incrementally."""

    def __init__(self, out_dir, start_index: int = 0):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.start_index = start_index
        self._pending: list = []
        self._saved = 0

    def append(self, latent: np.ndarray) -> None:
        self._pending.append(np.asarray(latent).copy())
        self.flush()

    def flush(self) -> None:
        while self._saved < len(self._pending):
            i = self.start_index + self._saved
            np.save(self.out_dir / f"latent_{i:03d}.npy",
                    self._pending[self._saved])
            self._saved += 1

    @property
    def count(self) -> int:
        return len(self._pending)


class CaptureProxy:
    """Wraps a decoder session, recording every latent it receives."""

    def __init__(self, sess, sink: LatentSink, input_name: str = "latent"):
        self._sess = sess
        self._sink = sink
        self._input_name = input_name

    def run(self, outputs, feed, *args, **kwargs):
        if self._input_name in feed:
            self._sink.append(feed[self._input_name])
        return self._sess.run(outputs, feed, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._sess, name)
