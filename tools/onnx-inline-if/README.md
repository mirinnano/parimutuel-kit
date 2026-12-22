# onnx-inline-if

PyTorch sometimes exports `squeeze(dim)` as an `If`: squeeze when the size is 1, otherwise pass the value through. Runtimes that do not support `If` cannot load such a model. This script replaces that one pattern by a plain `Squeeze`.

```sh
pip install onnx onnxruntime numpy
python onnx_inline_if.py model.onnx fixed.onnx --dim batch=1
```

It runs both models on random inputs and writes the new one only if every output is identical.

- Open dimensions need a size: `--dim NAME=SIZE`. Give the size you will use, because the comparison covers no other.
- Any other `If` is left alone, including an `If` nested inside another.
- Inputs may be float, double, int32, int64 or bool. Integer inputs are tested with 0 and 1 only.

Tests: `pip install pytest && pytest`
