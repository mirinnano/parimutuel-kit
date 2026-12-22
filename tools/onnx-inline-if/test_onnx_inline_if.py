import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h

from onnx_inline_if import inline, max_difference

TOOL = Path(__file__).with_name("onnx_inline_if.py")


def model(width, other="Identity"):
    """z = -squeeze(x, 1) for x of shape [2, width], with the squeeze exported as an If."""
    out = lambda n: h.make_tensor_value_info(n, T.FLOAT, None)
    then = h.make_graph([h.make_node("Constant", [], ["ax"], value=h.make_tensor("v", T.INT64, [1], [1])), h.make_node("Squeeze", ["x", "ax"], ["t"])], "then", [], [out("t")])
    els = h.make_graph([h.make_node(other, ["x"], ["e"])], "else", [], [out("e")])
    nodes = [
        h.make_node("Constant", [], ["one"], value=h.make_tensor("o", T.INT64, [], [1])),
        h.make_node("Constant", [], ["i"], value=h.make_tensor("i_", T.INT64, [], [1])),
        h.make_node("Shape", ["x"], ["s"]),
        h.make_node("Gather", ["s", "i"], ["d"]),
        h.make_node("Equal", ["d", "one"], ["c"]),
        h.make_node("If", ["c"], ["y"], name="pick", then_branch=then, else_branch=els),
        h.make_node("Neg", ["y"], ["z"]),
    ]
    g = h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, [2, width])], [h.make_tensor_value_info("z", T.FLOAT, [None] if width == 1 or isinstance(width, str) else [None, None])])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(m)
    return m


def run(tmp_path, m, *args):
    onnx.save(m, tmp_path / "a.onnx")
    r = subprocess.run([sys.executable, str(TOOL), str(tmp_path / "a.onnx"), str(tmp_path / "b.onnx"), *args], capture_output=True, text=True)
    return r, tmp_path / "b.onnx"


def test_replaces_if_and_keeps_output(tmp_path):
    r, out = run(tmp_path, model(1))
    assert r.returncode == 0, r.stderr
    assert "If" not in [n.op_type for n in onnx.load(out).graph.node]


def test_refuses_when_the_dimension_is_not_one(tmp_path):
    r, out = run(tmp_path, model(3))
    assert r.returncode != 0 and not out.exists()


def test_leaves_other_ifs_alone(tmp_path):
    new, done, left = inline(model(1, other="Abs"))
    assert (done, left) == (0, ["pick"]) and "If" in [n.op_type for n in new.graph.node]
    r, out = run(tmp_path, model(1, other="Abs"))
    assert r.returncode != 0 and not out.exists()


def test_dynamic_dimension_must_be_given(tmp_path):
    r, _ = run(tmp_path, model("w"))
    assert r.returncode != 0 and "--dim" in r.stderr
    r, out = run(tmp_path, model("w"), "--dim", "w=1")
    assert r.returncode == 0 and out.exists()


def test_source_is_not_modified():
    m = model(1)
    before = m.SerializeToString()
    new, _, _ = inline(m)
    assert m.SerializeToString() == before and max_difference(m, new, {}) == 0.0


def test_difference_is_detected():
    m = model(1)
    new, _, _ = inline(m)
    new.graph.node[-1].op_type = "Abs"
    assert max_difference(m, new, {}) > 0 and np.isfinite(max_difference(m, new, {}))
