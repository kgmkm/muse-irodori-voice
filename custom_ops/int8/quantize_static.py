#!/usr/bin/env python3
"""Static quantization (QDQ) of the Snake-fused DACVAE decoder.

Quantizes Conv / ConvTranspose weights and activations to int8 using
real decoder-input latents for calibration. SnakeFused is a
custom-domain op outside the quantizer's registry, so it passes
through untouched and its inputs/outputs stay float32; Q/DQ pairs are
inserted on the convolution side only.

Run add_snake_valueinfo.py on the fused graph first: without float32
value_info on the SnakeFused outputs, the quantizer cannot infer the
dtype of the tensors feeding most Convs and silently skips them.

The calibrator builds its own InferenceSession (onnxruntime's
calibrate.py calls onnxruntime.InferenceSession with its own
SessionOptions) and would fail on the SnakeFused custom op. We patch
the constructor — the same technique the resident daemon uses — to
register the custom-op library on whatever SessionOptions the caller
supplies. Pass --lib pointing at the library built by custom_ops/.

Usage:
  quantize_static.py --src clean_with_snake_valueinfo.onnx \
      --out dacvae_decode_snake_fused_clean_staticint8_qdq.onnx \
      --latents calibration_latents \
      --lib /path/to/libirodori_snake_op_rust.so

Memory note: calibration keeps every intermediate output of the
augmented model alive. Start from a few short latents and watch RSS;
large real-latent sets ran out of memory in our environment.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                      QuantType, quantize_static)


def install_custom_op_patch(lib: str) -> None:
    real_session = ort.InferenceSession

    def _session_with_lib(path, sess_options=None, **kwargs):
        if sess_options is None:
            sess_options = ort.SessionOptions()
        try:
            sess_options.register_custom_ops_library(lib)
        except Exception:
            pass  # already registered on this options object
        return real_session(path, sess_options, **kwargs)

    ort.InferenceSession = _session_with_lib


class LatentReader(CalibrationDataReader):
    def __init__(self, lat_dir: Path, input_name: str):
        self.files = sorted(lat_dir.glob("latent_*.npy"))
        self.input_name = input_name
        self.it = iter(self.files)
        print(f"calibration latents: {len(self.files)}")

    def get_next(self):
        try:
            f = next(self.it)
        except StopIteration:
            return None
        return {self.input_name: np.load(f)}


def detect_input_name(model_path: str) -> str:
    m = onnx.load(model_path)
    init = {i.name for i in m.graph.initializer}
    for vi in m.graph.input:
        if vi.name not in init:
            return vi.name
    raise ValueError("no non-initializer graph input found")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True,
                    help="value_info-annotated fused decoder graph")
    ap.add_argument("--out", required=True, help="quantized graph to write")
    ap.add_argument("--latents", required=True,
                    help="directory of latent_NNN.npy calibration files")
    ap.add_argument("--lib", required=True,
                    help="custom-op shared library built by custom_ops/")
    ap.add_argument("--input-name", default=None,
                    help="decoder input tensor name "
                         "(default: auto-detect, 'latent' in this pipeline)")
    args = ap.parse_args()

    install_custom_op_patch(args.lib)
    input_name = args.input_name or detect_input_name(args.src)

    quantize_static(
        model_input=args.src,
        model_output=args.out,
        calibration_data_reader=LatentReader(Path(args.latents), input_name),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["Conv", "ConvTranspose"],
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QInt8,
    )
    print("wrote", args.out, Path(args.out).stat().st_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
