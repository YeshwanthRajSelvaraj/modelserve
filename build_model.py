"""Compile a nearest-template digit recognizer into a dynamic-batch ONNX graph."""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# Top, upper right, lower right, bottom, lower left, upper left, middle.
CODES = ("1111110", "0110000", "1101101", "1111001", "0110011",
         "1011011", "1011111", "1110000", "1111111", "1111011")


def build():
    templates = np.array([list(map(int, s)) for s in CODES], dtype=np.float32)
    # -||x-t||^2 = 2 x.t - ||t||^2 - ||x||^2. The last term is shared.
    w = numpy_helper.from_array(2 * templates.T, "W")
    b = numpy_helper.from_array(-np.square(templates).sum(axis=1), "B")
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["segments", "W", "B"], ["scores"])],
        "segment-reader",
        [helper.make_tensor_value_info("segments", TensorProto.FLOAT, ["batch", 7])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["batch", 10])],
        initializer=[w, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, "digits.onnx")
    Path("docs/templates.json").write_text(json.dumps(CODES) + "\n")


if __name__ == "__main__":
    build()
