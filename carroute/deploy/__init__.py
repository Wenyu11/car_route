"""Optional ONNX deployment tooling, independent of training dependencies."""

from importlib.util import find_spec

FORMAT = "carroute-steering-v1"


def available():
    return all(find_spec(name) is not None for name in ("onnx", "onnxruntime"))
