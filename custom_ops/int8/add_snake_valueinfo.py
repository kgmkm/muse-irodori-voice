#!/usr/bin/env python3
"""Add float32 value_info for every custom-op (SnakeFused) output tensor.

ORT's quantizer infers tensor dtypes from value_info; custom-op outputs
have none, so Conv nodes downstream of a SnakeFused were silently
skipped by the quantizer (in our run only 2 of 27 Convs were quantized
before this fix). SnakeFused is elementwise (y = x + sin^2(a*x)/a), so
its output has the same dtype (float32) as its input x.

Only the dtype is declared, NOT the shape: declaring symbolic shapes
backfired — a shared dim_param ("time") collided across upsampling
stages and ORT's buffer planner failed at runtime. Unknown rank is
valid ONNX and the quantizer only needs the element type.

Usage:
  add_snake_valueinfo.py --src dacvae_decode_snake_fused_clean.onnx \
      --out clean_with_snake_valueinfo.onnx [--op-type SnakeFused]
"""
import argparse
import sys
from pathlib import Path

import onnx
from onnx import TensorProto


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="fused decoder graph")
    ap.add_argument("--out", required=True, help="annotated copy to write")
    ap.add_argument("--op-type", default="SnakeFused",
                    help="custom op whose outputs get value_info")
    args = ap.parse_args()

    m = onnx.load(args.src)
    g = m.graph
    known = {vi.name for vi in
             list(g.input) + list(g.value_info) + list(g.output)}

    added = 0
    for n in g.node:
        if n.op_type != args.op_type:
            continue
        out_name = n.output[0]
        if out_name in known:
            continue
        vi = onnx.ValueInfoProto()
        vi.name = out_name
        vi.type.tensor_type.elem_type = TensorProto.FLOAT
        g.value_info.append(vi)
        known.add(out_name)
        added += 1
    print(f"added value_info for {added} {args.op_type} outputs")
    onnx.save(m, args.out)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
