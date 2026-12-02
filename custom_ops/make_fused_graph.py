#!/usr/bin/env python3
"""Rewrite a DACVAE decoder graph, fusing every Snake activation chain
(Mul -> Sin -> Pow(2) -> Mul(1/alpha) -> Add) into a single SnakeFused
custom-op node (domain "irodori.custom").

The chain layout (which nodes form a chain, and the x / alpha / output
tensor names) is read from a chains.json file. The bundled chains.json
describes the 29 chains of the Irodori-TTS DACVAE decoder graph
(dacvae_decode.onnx) distributed with muse-irodori-voice.

Usage:
    python3 make_fused_graph.py --src dacvae_decode.onnx \
        --out dacvae_decode_snake_fused.onnx [--chains chains.json]

--chains defaults to the chains.json next to this script.
"""
import argparse
import json
from pathlib import Path

import onnx
from onnx import helper


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="input decoder graph (.onnx)")
    ap.add_argument("--out", required=True, help="output fused graph (.onnx)")
    ap.add_argument(
        "--chains",
        default=str(Path(__file__).with_name("chains.json")),
        help="chain layout JSON (default: chains.json next to this script)",
    )
    args = ap.parse_args()

    chains = json.load(open(args.chains))
    remove = set()
    fused_at = {}  # Add node name -> (x, alpha, out, prefix)
    for c in chains:
        for n in c["remove"]:
            remove.add(n)
        add_name = [n for n in c["remove"] if n.endswith("/Add")][0]
        prefix = c["sin"].rsplit("/Sin", 1)[0]
        fused_at[add_name] = (c["x"], c["alpha"], c["out"], prefix + "/SnakeFused")

    m = onnx.load(args.src)
    g = m.graph
    new_nodes = []
    n_fused = 0
    for node in g.node:
        if node.name in fused_at:
            x, alpha, out, name = fused_at[node.name]
            new_nodes.append(helper.make_node("SnakeFused", [x, alpha], [out],
                                              name=name, domain="irodori.custom"))
            n_fused += 1
        elif node.name in remove:
            continue
        else:
            new_nodes.append(node)
    del g.node[:]
    g.node.extend(new_nodes)
    print("nodes:", len(g.node), "fused inserted:", n_fused)

    # add custom opset import if missing
    if not any(o.domain == "irodori.custom" for o in m.opset_import):
        m.opset_import.append(helper.make_opsetid("irodori.custom", 1))
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
