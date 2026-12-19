#!/usr/bin/env python3
"""Write two small test graphs for checking the SnakeFused custom op:

  test_ref.onnx   — the reference 5-op chain
                    (Reciprocal -> Mul -> Sin -> Pow -> Mul -> Add)
  test_fused.onnx — a single SnakeFused node (domain "irodori.custom")

Both take x of shape [1, C, T] and a fixed random alpha initializer
(seed 7, C=96), and produce y. Run both (the fused one with the custom
op library registered) and compare the outputs; they must agree to
float rounding. See README.md for a runnable comparison snippet.

Usage:
    python3 make_test_graphs.py [--out-dir DIR]   (default: ./build)
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="build",
                    help="where to write the graphs (default: ./build)")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    C = 96
    alpha = rng.uniform(0.05, 2.5, size=(1, C, 1)).astype(np.float32)

    # reference chain graph: Mul -> Sin -> Pow -> Mul(Recip) -> Add
    init_alpha = helper.make_tensor("alpha", TensorProto.FLOAT, alpha.shape, alpha.flatten())
    init_two = helper.make_tensor("two", TensorProto.FLOAT, [], [2.0])
    nodes = [
        helper.make_node("Reciprocal", ["alpha"], ["ralpha"], name="Reciprocal"),
        helper.make_node("Mul", ["x", "alpha"], ["xa"], name="Mul"),
        helper.make_node("Sin", ["xa"], ["s"], name="Sin"),
        helper.make_node("Pow", ["s", "two"], ["s2"], name="Pow"),
        helper.make_node("Mul", ["ralpha", "s2"], ["term"], name="Mul_1"),
        helper.make_node("Add", ["x", "term"], ["y"], name="Add"),
    ]
    g = helper.make_graph(nodes, "ref",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, "T"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, C, "T"])],
        [init_alpha, init_two])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.save(m, str(out_dir / "test_ref.onnx"))

    # fused graph
    nodes2 = [helper.make_node("SnakeFused", ["x", "alpha"], ["y"], name="SnakeFused",
                               domain="irodori.custom")]
    g2 = helper.make_graph(nodes2, "fused",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, "T"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, C, "T"])],
        [init_alpha])
    m2 = helper.make_model(g2, opset_imports=[helper.make_opsetid("", 17),
                                              helper.make_opsetid("irodori.custom", 1)])
    m2.ir_version = 8
    onnx.save(m2, str(out_dir / "test_fused.onnx"))
    print("graphs written to", out_dir)


if __name__ == "__main__":
    main()
