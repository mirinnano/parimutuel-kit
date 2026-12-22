#!/usr/bin/env python3
"""Replace the If in "squeeze when the size is 1, otherwise pass through" by a plain Squeeze.

PyTorch can export squeeze(dim) this way, and runtimes without If (tract, for one) then fail to load the model.
The replacement is only correct when that dimension is always 1. The graph cannot prove it, so the outputs of
both models are compared before anything is written.

usage: onnx_inline_if.py IN.onnx OUT.onnx [--dim NAME=SIZE ...] [--runs 8]
"""
import argparse
import sys

import numpy as np
import onnx
import onnxruntime as ort


def _match(node):
    """(then, else) if this is the If we replace, otherwise None."""
    g = {a.name: a.g for a in node.attribute}
    then, other = g.get("then_branch"), g.get("else_branch")
    if then is None or other is None or len(node.output) != 1:
        return None
    t, e = [n.op_type for n in then.node], [n.op_type for n in other.node]
    if t != ["Constant", "Squeeze"] or e != ["Identity"]:
        return None
    const, squeeze = then.node
    # Both branches must use the same value.
    if len(squeeze.input) != 2 or squeeze.input[1] != const.output[0] or squeeze.input[0] != other.node[0].input[0]:
        return None
    if then.output[0].name != squeeze.output[0] or other.output[0].name != other.node[0].output[0]:
        return None
    return then, other


def inline(model):
    """Return (new model, number replaced, names of the Ifs left). The input model is not modified."""
    out = onnx.ModelProto()
    out.CopyFrom(model)
    nodes, done, left = [], 0, []
    for node in model.graph.node:
        m = _match(node) if node.op_type == "If" else None
        if m is None:
            nodes.append(node)
            if node.op_type == "If":
                left.append(node.name or node.output[0])
            continue
        const, squeeze = (onnx.NodeProto.FromString(n.SerializeToString()) for n in m[0].node)
        const.output[0] = squeeze.input[1] = f"{node.output[0]}__axes"
        squeeze.output[0] = node.output[0]
        const.name, squeeze.name = f"{node.output[0]}__axes", f"{node.output[0]}__squeeze"
        nodes += [const, squeeze]
        done += 1
    del out.graph.node[:]
    out.graph.node.extend(nodes)
    onnx.checker.check_model(out)
    return out, done, left


TYPES = {"tensor(float)": np.float32, "tensor(double)": np.float64, "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(bool)": np.bool_}


def max_difference(a, b, dims, runs=8, seed=0):
    """Largest output difference on random inputs, inf if shapes or NaN positions differ."""
    sa, sb = (ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]) for m in (a, b))
    rng, worst = np.random.default_rng(seed), 0.0
    for _ in range(runs):
        feed = {}
        for i in sa.get_inputs():
            missing = [d for d in i.shape if not isinstance(d, int) and d not in dims]
            if missing:
                raise ValueError(f"input {i.name} has open dimensions {missing}; set them with --dim")
            if i.type not in TYPES:
                raise ValueError(f"input {i.name} has unsupported type {i.type}")
            shape, t = [d if isinstance(d, int) else dims[d] for d in i.shape], TYPES[i.type]
            feed[i.name] = rng.normal(size=shape).astype(t) if np.issubdtype(t, np.floating) else rng.integers(0, 2, shape).astype(t)
        for x, y in zip(sa.run(None, feed), sb.run(None, feed)):
            if x.shape != y.shape or (np.issubdtype(x.dtype, np.floating) and (np.isnan(x) != np.isnan(y)).any()):
                return float("inf")
            if x.size:
                worst = max(worst, float(np.nanmax(np.abs(x.astype(np.float64) - y.astype(np.float64)), initial=0.0)))
    return worst


def main():
    p = argparse.ArgumentParser(description="Replace Ifs that only choose Squeeze or Identity")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--dim", action="append", default=[], metavar="NAME=SIZE", help="size of an open dimension")
    p.add_argument("--runs", type=int, default=8, help="random inputs to compare")
    a = p.parse_args()
    if a.runs < 1:
        p.error("--runs must be at least 1")
    try:
        dims = {k: int(v) for k, v in (d.split("=", 1) for d in a.dim)}
    except ValueError:
        p.error("--dim must look like NAME=SIZE")
    src = onnx.load(a.src)
    new, done, left = inline(src)
    if done == 0:
        sys.exit("no If to replace")
    try:
        d = max_difference(src, new, dims, a.runs)
    except ValueError as e:
        sys.exit(str(e))
    except Exception as e:  # Squeeze fails when the dimension is not 1
        sys.exit(f"not written, the new model does not run: {e}")
    if d != 0.0:
        sys.exit(f"not written, the output changes by {d}")
    onnx.save(new, a.dst)
    print(f"replaced {done}, outputs identical on {a.runs} random inputs" + (f"; left alone: {', '.join(left)}" if left else ""))


if __name__ == "__main__":
    main()
