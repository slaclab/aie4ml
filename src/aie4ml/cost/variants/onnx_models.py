"""What the calibration models of every op type are built from: integer tensors through QDQ at power-of-two scales."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Sequence

ELEMENT = {(8, False): 'INT8', (8, True): 'UINT8', (16, False): 'INT16', (32, False): 'INT32'}
NUMPY = {(8, False): 'int8', (8, True): 'uint8', (16, False): 'int16', (32, False): 'int32'}


def digest(value) -> str:
    """A short name for `value`: calibration's designs and benchmarks are named by what they are."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:12]


def quant(prefix: str, bits: int, frac: int, unsigned: bool = False) -> List[Any]:
    """The scale (2^-frac) and zero point of the integer tensor `prefix`."""
    from onnx import TensorProto, helper

    return [
        helper.make_tensor(f'{prefix}_scale', TensorProto.FLOAT, [], [float(2.0**-frac)]),
        helper.make_tensor(f'{prefix}_zp', getattr(TensorProto, ELEMENT[bits, unsigned]), [], [0]),
    ]


def dequantize(prefix: str, out: str) -> Any:
    """`prefix`_q dequantized as `out`."""
    from onnx import helper

    return helper.make_node('DequantizeLinear', [f'{prefix}_q', f'{prefix}_scale', f'{prefix}_zp'], [out])


def requantize(src: str, prefix: str, out: str) -> List[Any]:
    """`src` quantized to `prefix`_q and dequantized as `out`."""
    from onnx import helper

    return [
        helper.make_node('QuantizeLinear', [src, f'{prefix}_scale', f'{prefix}_zp'], [f'{prefix}_q']),
        dequantize(prefix, out),
    ]


def graph_input(name: str, bits: int, shape: Sequence[int], unsigned: bool = False) -> Any:
    from onnx import TensorProto, helper

    return helper.make_tensor_value_info(name, getattr(TensorProto, ELEMENT[bits, unsigned]), list(shape))


def model(name: str, nodes: List[Any], inputs: List[Any], output_shape: Sequence[int], inits: List[Any]) -> Any:
    """A graph of `nodes` from `inputs` to the float output `y`."""
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        nodes, name, inputs, [helper.make_tensor_value_info('y', TensorProto.FLOAT, list(output_shape))], inits
    )
    return helper.make_model(graph, opset_imports=[helper.make_operatorsetid('', 21)], ir_version=10)


def zeros(inputs: Dict[str, tuple]) -> Dict[str, Any]:
    """Simulation inputs: each input, by name, of (bits, unsigned, shape), all zero -- a kernel's cycles do not read
    its data."""
    import numpy as np

    return {name: np.zeros(shape, NUMPY[bits, unsigned]) for name, (bits, unsigned, shape) in inputs.items()}
