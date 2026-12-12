# -*- encoding: utf-8 -*-
"""Self-contained ONNX -> Core ML MIL converter for PaddleOCR / RapidOCR models.

Converts ONNX protobuf graphs directly to Core ML MLProgram (.mlpackage) via
``coremltools.converters.mil.Builder`` without requiring PyTorch.
"""

import json
import math
import os
import platform
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CONVERTER_VERSION = "v2"


class CoreMLConversionError(Exception):
    """Raised when an ONNX model cannot be converted to a Core ML MLProgram."""


def _import_onnx():
    try:
        import onnx
        from onnx import TensorProto, numpy_helper
    except ImportError as e:
        raise ImportError(
            "Converting .onnx models to Core ML requires the 'onnx' package "
            "(install via `pip install onnx`)."
        ) from e
    return onnx, TensorProto, numpy_helper


def _onnx_to_np_dtype(code: int):
    _, TensorProto, _ = _import_onnx()
    return {
        TensorProto.FLOAT: np.float32,
        TensorProto.FLOAT16: np.float16,
        TensorProto.DOUBLE: np.float64,
        TensorProto.INT32: np.int32,
        TensorProto.INT64: np.int64,
        TensorProto.INT8: np.int8,
        TensorProto.UINT8: np.uint8,
        TensorProto.BOOL: np.bool_,
    }.get(code, np.float32)


def _onnx_to_mil_dtype(code: int) -> str:
    _, TensorProto, _ = _import_onnx()
    return {
        TensorProto.FLOAT: "fp32",
        TensorProto.FLOAT16: "fp16",
        TensorProto.INT32: "int32",
        TensorProto.INT64: "int32",  # Core ML MLProgram prefers int32 indices
        TensorProto.BOOL: "bool",
    }.get(code, "fp32")


def _get_attrs(node: Any) -> Dict[str, Any]:
    onnx, TensorProto, numpy_helper = _import_onnx()
    attrs: Dict[str, Any] = {}
    for attr in node.attribute:
        val = onnx.helper.get_attribute_value(attr)
        if isinstance(val, bytes):
            val = val.decode("utf-8")
        elif isinstance(val, TensorProto):
            val = numpy_helper.to_array(val)
        attrs[attr.name] = val
    return attrs


def _resolve_reshape_shape(in_shape: Sequence[int], target: Sequence[int]) -> List[int]:
    """Resolve ONNX Reshape target shapes (including 0 and -1) into static ints."""
    src = [int(x) for x in in_shape]
    out = [int(x) for x in target]
    for i, dim in enumerate(out):
        if dim == 0:
            out[i] = src[i]
    neg_indices = [i for i, dim in enumerate(out) if dim == -1]
    if len(neg_indices) > 1:
        raise CoreMLConversionError(
            f"Invalid Reshape target with multiple -1: {target}"
        )
    if neg_indices:
        total = 1
        for dim in src:
            total *= dim
        known = 1
        for i, dim in enumerate(out):
            if i != neg_indices[0]:
                known *= dim
        out[neg_indices[0]] = total // known
    return out


def _normalize_pad(pads: Sequence[int]) -> List[int]:
    """Convert ONNX [top, left, bottom, right] to MIL [top, bottom, left, right]."""
    if len(pads) != 4:
        raise CoreMLConversionError(f"Expected 4D spatial pads, got {pads}")
    return [int(pads[0]), int(pads[2]), int(pads[1]), int(pads[3])]


def _compute_same_pads(
    in_h: int,
    in_w: int,
    kh: int,
    kw: int,
    sh: int,
    sw: int,
    dh: int,
    dw: int,
    auto_pad: str,
) -> List[int]:
    """Compute exact ONNX SAME_UPPER/SAME_LOWER spatial pads [top, bottom, left, right]."""
    oh = int(math.ceil(in_h / float(sh)))
    ow = int(math.ceil(in_w / float(sw)))
    eff_kh = (kh - 1) * dh + 1
    eff_kw = (kw - 1) * dw + 1
    pad_h = max((oh - 1) * sh + eff_kh - in_h, 0)
    pad_w = max((ow - 1) * sw + eff_kw - in_w, 0)
    if auto_pad == "SAME_LOWER":
        pb = pad_h // 2
        pt = pad_h - pb
        pr = pad_w // 2
        pl = pad_w - pr
    else:
        pt = pad_h // 2
        pb = pad_h - pt
        pl = pad_w // 2
        pr = pad_w - pl
    return [pt, pb, pl, pr]


def _macos_major_version() -> int:
    ver = platform.mac_ver()[0]
    if not ver:
        return 0
    try:
        return int(ver.split(".")[0])
    except ValueError:
        return 0


def supports_multifunction() -> bool:
    """Return True if coremltools and host macOS support Multifunction MLPrograms."""
    import coremltools as ct

    return (
        _macos_major_version() >= 15
        and hasattr(ct.utils, "MultiFunctionDescriptor")
        and hasattr(ct.utils, "save_multifunction")
        and hasattr(ct.target, "macOS15")
    )


def trace_output_shape(
    onnx_model: Any, input_shape: Tuple[int, ...]
) -> Tuple[int, ...]:
    """Compute exact output shape of an ONNX model for a concrete input shape.

    Mirrors ONNX integer spatial arithmetic for Conv / Pool / Reshape / Slice
    chains without requiring onnxruntime.
    """
    _, _, numpy_helper = _import_onnx()
    graph = onnx_model.graph
    inits: Dict[str, np.ndarray] = {
        t.name: numpy_helper.to_array(t) for t in graph.initializer
    }
    shapes: Dict[str, List[int]] = {graph.input[0].name: [int(d) for d in input_shape]}
    consts: Dict[str, np.ndarray] = dict(inits)

    def is_const(name: str) -> bool:
        return name in consts and name not in shapes

    def get_shp(name: str) -> List[int]:
        if name in shapes:
            return shapes[name]
        return [int(d) for d in consts[name].shape]

    for node in graph.node:
        op = node.op_type
        at = _get_attrs(node)
        ins = list(node.input)
        outs = list(node.output)
        o = outs[0]

        if op == "Constant":
            if "value" in at:
                consts[o] = np.asarray(at["value"])
            elif "value_float" in at:
                consts[o] = np.array(at["value_float"], dtype=np.float32)
            elif "value_int" in at:
                consts[o] = np.array(at["value_int"], dtype=np.int64)
            elif "value_floats" in at:
                consts[o] = np.array(at["value_floats"], dtype=np.float32)
            elif "value_ints" in at:
                consts[o] = np.array(at["value_ints"], dtype=np.int64)
        elif op in ("Identity", "Cast"):
            if is_const(ins[0]):
                consts[o] = consts[ins[0]]
            else:
                shapes[o] = list(get_shp(ins[0]))
        elif op == "Shape":
            consts[o] = np.array(get_shp(ins[0]), dtype=np.int64)
        elif op == "Gather":
            axis = int(at.get("axis", 0))
            if is_const(ins[0]) and is_const(ins[1]):
                consts[o] = np.take(
                    consts[ins[0]], consts[ins[1]].astype(np.int64), axis=axis
                )
            else:
                s0 = list(get_shp(ins[0]))
                s1 = list(get_shp(ins[1]))
                ax = axis if axis >= 0 else len(s0) + axis
                shapes[o] = s0[:ax] + s1 + s0[ax + 1 :]
        elif op == "Slice":
            if len(ins) >= 3:
                starts = [int(v) for v in consts[ins[1]].reshape(-1)]
                ends = [int(v) for v in consts[ins[2]].reshape(-1)]
                axes = (
                    [int(v) for v in consts[ins[3]].reshape(-1)]
                    if len(ins) > 3 and ins[3]
                    else list(range(len(starts)))
                )
                steps = (
                    [int(v) for v in consts[ins[4]].reshape(-1)]
                    if len(ins) > 4 and ins[4]
                    else [1] * len(starts)
                )
            else:
                starts = [int(v) for v in at["starts"]]
                ends = [int(v) for v in at["ends"]]
                axes = [int(v) for v in at.get("axes", list(range(len(starts))))]
                steps = [1] * len(starts)
            if is_const(ins[0]):
                arr = consts[ins[0]]
                sl = [slice(None)] * arr.ndim
                for ax, st, ed, sp in zip(axes, starts, ends, steps):
                    sl[ax] = slice(st, ed, sp)
                consts[o] = arr[tuple(sl)]
            else:
                shp = list(get_shp(ins[0]))
                rank = len(shp)
                for ax, st, ed, sp in zip(axes, starts, ends, steps):
                    ax = ax if ax >= 0 else rank + ax
                    dim = shp[ax]
                    if st < 0:
                        st += dim
                    if ed < 0:
                        ed += dim
                    st = max(0, min(st, dim))
                    ed = max(0, min(ed, dim))
                    shp[ax] = max(0, (ed - st + sp - 1) // sp)
                shapes[o] = shp
        elif op == "Squeeze":
            if "axes" in at:
                axes: Optional[List[int]] = [int(a) for a in at["axes"]]
            elif len(ins) > 1 and ins[1]:
                axes = [int(v) for v in consts[ins[1]].reshape(-1)]
            else:
                axes = None
            if is_const(ins[0]):
                consts[o] = (
                    np.squeeze(consts[ins[0]], axis=tuple(axes))
                    if axes is not None
                    else np.squeeze(consts[ins[0]])
                )
            else:
                shp = list(get_shp(ins[0]))
                rank = len(shp)
                if axes is None:
                    shapes[o] = [d for d in shp if d != 1]
                else:
                    ax_set = {a if a >= 0 else rank + a for a in axes}
                    shapes[o] = [d for i, d in enumerate(shp) if i not in ax_set]
        elif op == "Unsqueeze":
            axes = (
                [int(a) for a in at["axes"]]
                if "axes" in at
                else [int(v) for v in consts[ins[1]].reshape(-1)]
            )
            if is_const(ins[0]):
                arr = consts[ins[0]]
                for ax in sorted(axes):
                    arr = np.expand_dims(arr, axis=ax)
                consts[o] = arr
            else:
                shp = list(get_shp(ins[0]))
                out_rank = len(shp) + len(axes)
                for ax in sorted(a if a >= 0 else out_rank + a for a in axes):
                    shp.insert(ax, 1)
                shapes[o] = shp
        elif op == "Concat":
            axis = int(at["axis"])
            if all(is_const(i) for i in ins):
                consts[o] = np.concatenate(
                    [np.atleast_1d(consts[i]) for i in ins], axis=axis
                )
            else:
                s0 = list(get_shp(ins[0]))
                ax = axis if axis >= 0 else len(s0) + axis
                s0[ax] = sum(get_shp(i)[ax] for i in ins)
                shapes[o] = s0
        elif op == "Split":
            axis = int(at.get("axis", 0))
            s0 = list(get_shp(ins[0]))
            ax = axis if axis >= 0 else len(s0) + axis
            if len(ins) > 1 and ins[1]:
                sizes = [int(v) for v in consts[ins[1]].reshape(-1)]
            elif "split" in at:
                sizes = [int(v) for v in at["split"]]
            else:
                sizes = [s0[ax] // len(outs)] * len(outs)
            for out_i, sz in zip(outs, sizes):
                si = list(s0)
                si[ax] = sz
                shapes[out_i] = si
        elif op == "Reshape":
            tgt = consts[ins[1]].reshape(-1).tolist()
            if is_const(ins[0]):
                arr = consts[ins[0]]
                consts[o] = arr.reshape(_resolve_reshape_shape(arr.shape, tgt))
            else:
                shapes[o] = _resolve_reshape_shape(get_shp(ins[0]), tgt)
        elif op == "Flatten":
            axis = int(at.get("axis", 1))
            s = get_shp(ins[0])
            if axis < 0:
                axis += len(s)
            d0 = int(np.prod(s[:axis])) if axis > 0 else 1
            d1 = int(np.prod(s[axis:])) if axis < len(s) else 1
            shapes[o] = [d0, d1]
        elif op == "Transpose":
            perm = [int(p) for p in at["perm"]]
            if is_const(ins[0]):
                consts[o] = np.transpose(consts[ins[0]], perm)
            else:
                s = get_shp(ins[0])
                shapes[o] = [s[p] for p in perm]
        elif op == "Pad":
            s = list(get_shp(ins[0]))
            pads = (
                [int(v) for v in consts[ins[1]].reshape(-1)]
                if len(ins) > 1 and ins[1]
                else [int(v) for v in at["pads"]]
            )
            rank = len(s)
            shapes[o] = [s[i] + pads[i] + pads[i + rank] for i in range(rank)]
        elif op == "Conv":
            n_b, _, h, w = get_shp(ins[0])
            w_shp = consts[ins[1]].shape
            co, kh, kw = int(w_shp[0]), int(w_shp[2]), int(w_shp[3])
            sh, sw = [int(v) for v in at.get("strides", [1, 1])]
            dh, dw = [int(v) for v in at.get("dilations", [1, 1])]
            if at.get("auto_pad") in ("SAME_UPPER", "SAME_LOWER"):
                oh = int(math.ceil(h / float(sh)))
                ow = int(math.ceil(w / float(sw)))
            else:
                pt, pl, pb, pr = [int(v) for v in at.get("pads", [0, 0, 0, 0])]
                oh = (h + pt + pb - dh * (kh - 1) - 1) // sh + 1
                ow = (w + pl + pr - dw * (kw - 1) - 1) // sw + 1
            shapes[o] = [n_b, co, oh, ow]
        elif op == "ConvTranspose":
            n_b, _, h, w = get_shp(ins[0])
            w_shp = consts[ins[1]].shape
            groups = int(at.get("group", 1))
            co, kh, kw = int(w_shp[1]) * groups, int(w_shp[2]), int(w_shp[3])
            sh, sw = [int(v) for v in at.get("strides", [1, 1])]
            dh, dw = [int(v) for v in at.get("dilations", [1, 1])]
            pt, pl, pb, pr = [int(v) for v in at.get("pads", [0, 0, 0, 0])]
            oph, opw = [int(v) for v in at.get("output_padding", [0, 0])]
            oh = sh * (h - 1) + oph + ((kh - 1) * dh + 1) - pt - pb
            ow = sw * (w - 1) + opw + ((kw - 1) * dw + 1) - pl - pr
            shapes[o] = [n_b, co, oh, ow]
        elif op in ("MaxPool", "AveragePool"):
            n_b, c, h, w = get_shp(ins[0])
            kh, kw = [int(v) for v in at["kernel_shape"]]
            sh, sw = [int(v) for v in at.get("strides", [1, 1])]
            dh, dw = [int(v) for v in at.get("dilations", [1, 1])]
            ceil_mode = bool(at.get("ceil_mode", 0))
            auto_pad = at.get("auto_pad", "NOTSET")
            if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
                pt, pb, pl, pr = _compute_same_pads(
                    h, w, kh, kw, sh, sw, dh, dw, auto_pad
                )
            else:
                pt, pl, pb, pr = [int(v) for v in at.get("pads", [0, 0, 0, 0])]
            eff_kh = (kh - 1) * dh + 1
            eff_kw = (kw - 1) * dw + 1
            if ceil_mode:
                oh = int(math.ceil((h + pt + pb - eff_kh) / float(sh))) + 1
                ow = int(math.ceil((w + pl + pr - eff_kw) / float(sw))) + 1
            else:
                oh = (h + pt + pb - eff_kh) // sh + 1
                ow = (w + pl + pr - eff_kw) // sw + 1
            shapes[o] = [n_b, c, oh, ow]
        elif op == "Resize":
            n_b, c, h, w = get_shp(ins[0])
            if len(ins) > 3 and ins[3]:
                sizes = [int(v) for v in consts[ins[3]].reshape(-1)]
                shapes[o] = [n_b, c, sizes[2], sizes[3]]
            else:
                scales = consts[ins[2]].reshape(-1)
                shapes[o] = [
                    n_b,
                    c,
                    int(round(h * float(scales[2]))),
                    int(round(w * float(scales[3]))),
                ]
        elif op == "GlobalAveragePool":
            n_b, c, _, _ = get_shp(ins[0])
            shapes[o] = [n_b, c, 1, 1]
        elif op in ("ReduceMean", "ReduceSum", "ReduceMax"):
            s = list(get_shp(ins[0]))
            rank = len(s)
            if "axes" in at:
                axes_raw = [int(a) for a in at["axes"]]
            elif len(ins) > 1 and ins[1]:
                axes_raw = [int(v) for v in consts[ins[1]].reshape(-1)]
            else:
                axes_raw = list(range(rank))
            ax_set = {a if a >= 0 else rank + a for a in axes_raw}
            if bool(at.get("keepdims", 1)):
                shapes[o] = [1 if i in ax_set else d for i, d in enumerate(s)]
            else:
                shapes[o] = [d for i, d in enumerate(s) if i not in ax_set]
        elif op == "MatMul":
            sa = get_shp(ins[0])
            sb = get_shp(ins[1])
            shapes[o] = sa[:-1] + [sb[-1]]
        elif op == "Gemm":
            sa = get_shp(ins[0])
            sb = get_shp(ins[1])
            m_dim = sa[1] if bool(at.get("transA", 0)) else sa[0]
            n_dim = sb[0] if bool(at.get("transB", 0)) else sb[1]
            shapes[o] = [m_dim, n_dim]
        elif op in ("Add", "Sub", "Mul", "Div", "Pow"):
            sa = get_shp(ins[0])
            sb = get_shp(ins[1])
            rank = max(len(sa), len(sb))
            pa = [1] * (rank - len(sa)) + sa
            pb = [1] * (rank - len(sb)) + sb
            shapes[o] = [max(a, b) for a, b in zip(pa, pb)]
        else:
            shapes[o] = list(get_shp(ins[0]))

    return tuple(shapes[graph.output[0].name])


def build_static_mil_from_onnx(
    onnx_model: Any,
    static_shape: Tuple[int, ...],
    *,
    in_graph_argmax: bool = False,
):
    """Build a static-shape Core ML MIL program directly from an ONNX ModelProto."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    _, _, numpy_helper = _import_onnx()
    graph = onnx_model.graph
    inits: Dict[str, np.ndarray] = {
        t.name: numpy_helper.to_array(t) for t in graph.initializer
    }
    nodes = list(graph.node)
    in_name = graph.input[0].name
    out_name = graph.output[0].name
    in_spec = mb.TensorSpec(shape=static_shape, dtype=types.fp32)
    opset_target = getattr(ct.target, "macOS14", ct.target.macOS13)

    @mb.program(input_specs=[in_spec], opset_version=opset_target)
    def prog(x):
        env: Dict[str, Any] = {in_name: x}
        const_env: Dict[str, np.ndarray] = dict(inits)

        def is_const(name: str) -> bool:
            return name in const_env and name not in env

        def get_const(name: str) -> np.ndarray:
            if name in const_env:
                return const_env[name]
            raise CoreMLConversionError(
                f"Expected compile-time constant tensor: {name}"
            )

        def get_var(name: str):
            if name in env:
                return env[name]
            if name in const_env:
                arr = const_env[name]
                if arr.dtype == np.float64:
                    arr = arr.astype(np.float32)
                elif arr.dtype == np.int64:
                    arr = arr.astype(np.int32)
                var = mb.const(val=arr)
                env[name] = var
                return var
            raise CoreMLConversionError(f"Missing tensor in ONNX graph: {name}")

        for node in nodes:
            op = node.op_type
            at = _get_attrs(node)
            ins = list(node.input)
            outs = list(node.output)
            o = outs[0]

            if op == "Constant":
                if "value" in at:
                    const_env[o] = np.asarray(at["value"])
                elif "value_float" in at:
                    const_env[o] = np.array(at["value_float"], dtype=np.float32)
                elif "value_int" in at:
                    const_env[o] = np.array(at["value_int"], dtype=np.int64)
                elif "value_floats" in at:
                    const_env[o] = np.array(at["value_floats"], dtype=np.float32)
                elif "value_ints" in at:
                    const_env[o] = np.array(at["value_ints"], dtype=np.int64)
                else:
                    raise CoreMLConversionError(
                        f"Unsupported Constant attributes: {at}"
                    )

            elif op == "Identity":
                if is_const(ins[0]):
                    const_env[o] = get_const(ins[0])
                else:
                    env[o] = get_var(ins[0])

            elif op == "Cast":
                to_code = int(at["to"])
                if is_const(ins[0]):
                    np_dt = _onnx_to_np_dtype(to_code)
                    const_env[o] = get_const(ins[0]).astype(np_dt)
                else:
                    mil_dt = _onnx_to_mil_dtype(to_code)
                    env[o] = mb.cast(x=get_var(ins[0]), dtype=mil_dt)

            elif op == "Shape":
                shp = [int(d) for d in get_var(ins[0]).shape]
                const_env[o] = np.array(shp, dtype=np.int64)

            elif op == "Gather":
                axis = int(at.get("axis", 0))
                if is_const(ins[0]) and is_const(ins[1]):
                    data = get_const(ins[0])
                    indices = get_const(ins[1]).astype(np.int64)
                    const_env[o] = np.take(data, indices, axis=axis)
                else:
                    env[o] = mb.gather(
                        x=get_var(ins[0]), indices=get_var(ins[1]), axis=axis
                    )

            elif op == "Slice":
                if len(ins) >= 3:
                    starts = [int(v) for v in get_const(ins[1]).reshape(-1)]
                    ends = [int(v) for v in get_const(ins[2]).reshape(-1)]
                    axes = (
                        [int(v) for v in get_const(ins[3]).reshape(-1)]
                        if len(ins) > 3 and ins[3]
                        else list(range(len(starts)))
                    )
                    steps = (
                        [int(v) for v in get_const(ins[4]).reshape(-1)]
                        if len(ins) > 4 and ins[4]
                        else [1] * len(starts)
                    )
                else:
                    starts = [int(v) for v in at["starts"]]
                    ends = [int(v) for v in at["ends"]]
                    axes = [int(v) for v in at.get("axes", list(range(len(starts))))]
                    steps = [1] * len(starts)

                if is_const(ins[0]):
                    arr = get_const(ins[0])
                    sl = [slice(None)] * arr.ndim
                    for ax, st, ed, sp in zip(axes, starts, ends, steps):
                        sl[ax] = slice(st, ed, sp)
                    const_env[o] = arr[tuple(sl)]
                else:
                    inp = get_var(ins[0])
                    shp = [int(d) for d in inp.shape]
                    rank = len(shp)
                    begin = [0] * rank
                    end = list(shp)
                    stride = [1] * rank
                    for ax, st, ed, sp in zip(axes, starts, ends, steps):
                        ax = ax if ax >= 0 else rank + ax
                        dim = shp[ax]
                        if st < 0:
                            st += dim
                        if ed < 0:
                            ed += dim
                        begin[ax] = max(0, min(st, dim))
                        end[ax] = max(0, min(ed, dim))
                        stride[ax] = sp
                    env[o] = mb.slice_by_index(
                        x=inp, begin=begin, end=end, stride=stride
                    )

            elif op == "Squeeze":
                if "axes" in at:
                    axes: Optional[List[int]] = [int(a) for a in at["axes"]]
                elif len(ins) > 1 and ins[1]:
                    axes = [int(v) for v in get_const(ins[1]).reshape(-1)]
                else:
                    axes = None
                if is_const(ins[0]):
                    const_env[o] = (
                        np.squeeze(get_const(ins[0]), axis=tuple(axes))
                        if axes is not None
                        else np.squeeze(get_const(ins[0]))
                    )
                else:
                    inp = get_var(ins[0])
                    if axes is None:
                        axes = [i for i, d in enumerate(inp.shape) if int(d) == 1]
                    env[o] = mb.squeeze(x=inp, axes=axes)

            elif op == "Unsqueeze":
                axes = (
                    [int(a) for a in at["axes"]]
                    if "axes" in at
                    else [int(v) for v in get_const(ins[1]).reshape(-1)]
                )
                if is_const(ins[0]):
                    arr = get_const(ins[0])
                    for ax in sorted(axes):
                        arr = np.expand_dims(arr, axis=ax)
                    const_env[o] = arr
                else:
                    env[o] = mb.expand_dims(x=get_var(ins[0]), axes=axes)

            elif op == "Concat":
                axis = int(at["axis"])
                if all(is_const(i) for i in ins):
                    const_env[o] = np.concatenate(
                        [np.atleast_1d(get_const(i)) for i in ins], axis=axis
                    )
                else:
                    env[o] = mb.concat(values=[get_var(i) for i in ins], axis=axis)

            elif op == "Split":
                axis = int(at.get("axis", 0))
                inp = get_var(ins[0])
                if len(ins) > 1 and ins[1]:
                    split_sizes = [int(v) for v in get_const(ins[1]).reshape(-1)]
                    res = mb.split(x=inp, split_sizes=split_sizes, axis=axis)
                elif "split" in at:
                    res = mb.split(
                        x=inp, split_sizes=[int(v) for v in at["split"]], axis=axis
                    )
                else:
                    res = mb.split(x=inp, num_splits=len(outs), axis=axis)
                if not isinstance(res, (tuple, list)):
                    res = (res,)
                for out_name_i, val_i in zip(outs, res):
                    env[out_name_i] = val_i

            elif op == "Reshape":
                target = get_const(ins[1]).reshape(-1).tolist()
                if is_const(ins[0]):
                    arr = get_const(ins[0])
                    resolved = _resolve_reshape_shape(arr.shape, target)
                    const_env[o] = arr.reshape(resolved)
                else:
                    inp = get_var(ins[0])
                    resolved = _resolve_reshape_shape(inp.shape, target)
                    env[o] = mb.reshape(x=inp, shape=resolved)

            elif op == "Flatten":
                axis = int(at.get("axis", 1))
                inp = get_var(ins[0])
                shp = [int(d) for d in inp.shape]
                if axis < 0:
                    axis += len(shp)
                d0 = int(np.prod(shp[:axis])) if axis > 0 else 1
                d1 = int(np.prod(shp[axis:])) if axis < len(shp) else 1
                env[o] = mb.reshape(x=inp, shape=[d0, d1])

            elif op == "Transpose":
                perm = [int(p) for p in at["perm"]]
                if is_const(ins[0]):
                    const_env[o] = np.transpose(get_const(ins[0]), perm)
                else:
                    env[o] = mb.transpose(x=get_var(ins[0]), perm=perm)

            elif op == "Pad":
                inp = get_var(ins[0])
                mode = str(at.get("mode", "constant"))
                pads = (
                    [int(v) for v in get_const(ins[1]).reshape(-1)]
                    if len(ins) > 1 and ins[1]
                    else [int(v) for v in at["pads"]]
                )
                rank = len(inp.shape)
                mil_pad: List[int] = []
                for ax in range(rank):
                    mil_pad.extend([pads[ax], pads[ax + rank]])
                const_val = 0.0
                if len(ins) > 2 and ins[2]:
                    const_val = float(get_const(ins[2]).reshape(-1)[0])
                elif "value" in at:
                    const_val = float(at["value"])
                mil_mode_map = {
                    "constant": "constant",
                    "reflect": "reflect",
                    "edge": "replicate",
                }
                if mode not in mil_mode_map:
                    raise CoreMLConversionError(f"Unsupported Pad mode: {mode}")
                mil_mode = mil_mode_map[mode]
                pad_kwargs: Dict[str, Any] = {
                    "x": inp,
                    "pad": mil_pad,
                    "mode": mil_mode,
                }
                if mil_mode == "constant":
                    pad_kwargs["constant_val"] = np.float32(const_val)
                env[o] = mb.pad(**pad_kwargs)

            elif op == "Conv":
                inp = get_var(ins[0])
                w = get_const(ins[1]).astype(np.float32)
                b = (
                    get_const(ins[2]).astype(np.float32)
                    if len(ins) > 2 and ins[2]
                    else None
                )
                strides = [int(v) for v in at.get("strides", [1, 1])]
                dilations = [int(v) for v in at.get("dilations", [1, 1])]
                groups = int(at.get("group", 1))
                auto_pad = at.get("auto_pad", "NOTSET")
                if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
                    in_h, in_w = int(inp.shape[2]), int(inp.shape[3])
                    kh, kw = int(w.shape[2]), int(w.shape[3])
                    pad = _compute_same_pads(
                        in_h,
                        in_w,
                        kh,
                        kw,
                        strides[0],
                        strides[1],
                        dilations[0],
                        dilations[1],
                        auto_pad,
                    )
                    pad_type = "custom" if any(pad) else "valid"
                else:
                    pad = _normalize_pad(at.get("pads", [0, 0, 0, 0]))
                    pad_type = "custom" if any(pad) else "valid"
                kw_args: Dict[str, Any] = {
                    "x": inp,
                    "weight": mb.const(val=w),
                    "strides": strides,
                    "dilations": dilations,
                    "groups": groups,
                    "pad_type": pad_type,
                }
                if pad_type == "custom":
                    kw_args["pad"] = pad
                if b is not None:
                    kw_args["bias"] = mb.const(val=b)
                env[o] = mb.conv(**kw_args)

            elif op == "ConvTranspose":
                inp = get_var(ins[0])
                w = get_const(ins[1]).astype(np.float32)
                b = (
                    get_const(ins[2]).astype(np.float32)
                    if len(ins) > 2 and ins[2]
                    else None
                )
                strides = [int(v) for v in at.get("strides", [1, 1])]
                dilations = [int(v) for v in at.get("dilations", [1, 1])]
                groups = int(at.get("group", 1))
                pad = _normalize_pad(at.get("pads", [0, 0, 0, 0]))
                out_pad = [int(v) for v in at.get("output_padding", [0, 0])]
                kw_args = {
                    "x": inp,
                    "weight": mb.const(val=w),
                    "strides": strides,
                    "dilations": dilations,
                    "groups": groups,
                    "pad_type": "custom" if any(pad) else "valid",
                }
                if any(pad):
                    kw_args["pad"] = pad
                if any(out_pad):
                    n_b, _, in_h, in_w = (int(d) for d in inp.shape)
                    co = int(w.shape[1]) * groups
                    kh, kw = int(w.shape[2]), int(w.shape[3])
                    oh = (
                        strides[0] * (in_h - 1)
                        + out_pad[0]
                        + ((kh - 1) * dilations[0] + 1)
                        - pad[0]
                        - pad[1]
                    )
                    ow = (
                        strides[1] * (in_w - 1)
                        + out_pad[1]
                        + ((kw - 1) * dilations[1] + 1)
                        - pad[2]
                        - pad[3]
                    )
                    kw_args["output_shape"] = [n_b, co, oh, ow]
                if b is not None:
                    kw_args["bias"] = mb.const(val=b)
                env[o] = mb.conv_transpose(**kw_args)

            elif op == "BatchNormalization":
                inp = get_var(ins[0])
                scale = get_const(ins[1]).astype(np.float32)
                bias = get_const(ins[2]).astype(np.float32)
                mean = get_const(ins[3]).astype(np.float32)
                var = get_const(ins[4]).astype(np.float32)
                eps = float(at.get("epsilon", 1e-5))
                inv = scale / np.sqrt(var + eps)
                shift = bias - mean * inv
                shape = [1, -1] + [1] * (len(inp.shape) - 2)
                env[o] = mb.add(
                    x=mb.mul(x=inp, y=mb.const(val=inv.reshape(shape))),
                    y=mb.const(val=shift.reshape(shape)),
                )

            elif op == "Add":
                if is_const(ins[0]) and is_const(ins[1]):
                    const_env[o] = get_const(ins[0]) + get_const(ins[1])
                else:
                    env[o] = mb.add(x=get_var(ins[0]), y=get_var(ins[1]))

            elif op == "Sub":
                if is_const(ins[0]) and is_const(ins[1]):
                    const_env[o] = get_const(ins[0]) - get_const(ins[1])
                else:
                    env[o] = mb.sub(x=get_var(ins[0]), y=get_var(ins[1]))

            elif op == "Mul":
                if is_const(ins[0]) and is_const(ins[1]):
                    const_env[o] = get_const(ins[0]) * get_const(ins[1])
                else:
                    env[o] = mb.mul(x=get_var(ins[0]), y=get_var(ins[1]))

            elif op == "Div":
                if is_const(ins[0]) and is_const(ins[1]):
                    const_env[o] = get_const(ins[0]) / get_const(ins[1])
                else:
                    env[o] = mb.real_div(x=get_var(ins[0]), y=get_var(ins[1]))

            elif op == "Pow":
                env[o] = mb.pow(x=get_var(ins[0]), y=get_var(ins[1]))

            elif op == "Sqrt":
                env[o] = mb.sqrt(x=get_var(ins[0]))

            elif op == "Relu":
                env[o] = mb.relu(x=get_var(ins[0]))

            elif op == "LeakyRelu":
                env[o] = mb.leaky_relu(
                    x=get_var(ins[0]), alpha=float(at.get("alpha", 0.01))
                )

            elif op == "Sigmoid":
                env[o] = mb.sigmoid(x=get_var(ins[0]))

            elif op == "Tanh":
                env[o] = mb.tanh(x=get_var(ins[0]))

            elif op == "Erf":
                env[o] = mb.erf(x=get_var(ins[0]))

            elif op == "HardSigmoid":
                alpha = float(at.get("alpha", 0.2))
                beta = float(at.get("beta", 0.5))
                env[o] = mb.clip(
                    x=mb.add(
                        x=mb.mul(x=get_var(ins[0]), y=mb.const(val=np.float32(alpha))),
                        y=mb.const(val=np.float32(beta)),
                    ),
                    alpha=0.0,
                    beta=1.0,
                )

            elif op == "HardSwish":
                inp = get_var(ins[0])
                hs = mb.clip(
                    x=mb.add(
                        x=mb.mul(x=inp, y=mb.const(val=np.float32(1.0 / 6.0))),
                        y=mb.const(val=np.float32(0.5)),
                    ),
                    alpha=0.0,
                    beta=1.0,
                )
                env[o] = mb.mul(x=inp, y=hs)

            elif op == "Clip":
                inp = get_var(ins[0])
                min_v = None
                max_v = None
                if len(ins) > 1 and ins[1]:
                    min_v = float(get_const(ins[1]).reshape(-1)[0])
                elif "min" in at:
                    min_v = float(at["min"])
                if len(ins) > 2 and ins[2]:
                    max_v = float(get_const(ins[2]).reshape(-1)[0])
                elif "max" in at:
                    max_v = float(at["max"])
                if min_v is not None and max_v is not None:
                    env[o] = mb.clip(x=inp, alpha=min_v, beta=max_v)
                elif min_v is not None:
                    env[o] = mb.maximum(x=inp, y=mb.const(val=np.float32(min_v)))
                elif max_v is not None:
                    env[o] = mb.minimum(x=inp, y=mb.const(val=np.float32(max_v)))
                else:
                    env[o] = inp

            elif op == "GlobalAveragePool":
                env[o] = mb.reduce_mean(x=get_var(ins[0]), axes=[2, 3], keep_dims=True)

            elif op in ("ReduceMean", "ReduceSum", "ReduceMax"):
                inp = get_var(ins[0])
                if "axes" in at:
                    axes = [int(a) for a in at["axes"]]
                elif len(ins) > 1 and ins[1]:
                    axes = [int(v) for v in get_const(ins[1]).reshape(-1)]
                else:
                    axes = list(range(len(inp.shape)))
                kd = bool(at.get("keepdims", 1))
                if op == "ReduceMean":
                    env[o] = mb.reduce_mean(x=inp, axes=axes, keep_dims=kd)
                elif op == "ReduceSum":
                    env[o] = mb.reduce_sum(x=inp, axes=axes, keep_dims=kd)
                else:
                    env[o] = mb.reduce_max(x=inp, axes=axes, keep_dims=kd)

            elif op == "MaxPool":
                inp = get_var(ins[0])
                ks = [int(v) for v in at["kernel_shape"]]
                strides = [int(v) for v in at.get("strides", [1, 1])]
                dilations = [int(v) for v in at.get("dilations", [1, 1])]
                ceil_mode = bool(at.get("ceil_mode", 0))
                auto_pad = at.get("auto_pad", "NOTSET")
                if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
                    pad = _compute_same_pads(
                        int(inp.shape[2]),
                        int(inp.shape[3]),
                        ks[0],
                        ks[1],
                        strides[0],
                        strides[1],
                        dilations[0],
                        dilations[1],
                        auto_pad,
                    )
                else:
                    pad = _normalize_pad(at.get("pads", [0, 0, 0, 0]))
                env[o] = mb.max_pool(
                    x=inp,
                    kernel_sizes=ks,
                    strides=strides,
                    pad_type="custom" if any(pad) else "valid",
                    ceil_mode=ceil_mode,
                    **({"pad": pad} if any(pad) else {}),
                )

            elif op == "AveragePool":
                inp = get_var(ins[0])
                ks = [int(v) for v in at["kernel_shape"]]
                strides = [int(v) for v in at.get("strides", [1, 1])]
                ceil_mode = bool(at.get("ceil_mode", 0))
                auto_pad = at.get("auto_pad", "NOTSET")
                if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
                    pad = _compute_same_pads(
                        int(inp.shape[2]),
                        int(inp.shape[3]),
                        ks[0],
                        ks[1],
                        strides[0],
                        strides[1],
                        1,
                        1,
                        auto_pad,
                    )
                else:
                    pad = _normalize_pad(at.get("pads", [0, 0, 0, 0]))
                env[o] = mb.avg_pool(
                    x=inp,
                    kernel_sizes=ks,
                    strides=strides,
                    pad_type="custom" if any(pad) else "valid",
                    ceil_mode=ceil_mode,
                    exclude_padding_from_average=not bool(
                        at.get("count_include_pad", 0)
                    ),
                    **({"pad": pad} if any(pad) else {}),
                )

            elif op == "Resize":
                inp = get_var(ins[0])
                mode = str(at.get("mode", "nearest"))
                in_h, in_w = int(inp.shape[2]), int(inp.shape[3])
                if len(ins) > 3 and ins[3]:
                    sizes = [int(v) for v in get_const(ins[3]).reshape(-1)]
                    out_h, out_w = sizes[2], sizes[3]
                    sh = out_h / float(in_h)
                    sw = out_w / float(in_w)
                else:
                    scales = get_const(ins[2]).reshape(-1)
                    sh, sw = float(scales[2]), float(scales[3])
                    out_h, out_w = int(round(in_h * sh)), int(round(in_w * sw))

                if mode == "nearest":
                    if (
                        abs(sh - round(sh)) < 1e-5
                        and abs(sw - round(sw)) < 1e-5
                        and sh >= 1.0
                        and sw >= 1.0
                    ):
                        env[o] = mb.upsample_nearest_neighbor(
                            x=inp,
                            scale_factor_height=int(round(sh)),
                            scale_factor_width=int(round(sw)),
                        )
                    else:
                        env[o] = mb.resize_nearest_neighbor(
                            x=inp, target_size_height=out_h, target_size_width=out_w
                        )
                elif mode == "linear":
                    ctm = str(at.get("coordinate_transformation_mode", "half_pixel"))
                    if ctm == "align_corners":
                        sampling_mode = "ALIGN_CORNERS"
                    elif ctm in ("half_pixel", "pytorch_half_pixel"):
                        sampling_mode = "UNALIGN_CORNERS"
                    else:
                        sampling_mode = "DEFAULT"
                    env[o] = mb.resize_bilinear(
                        x=inp,
                        target_size_height=out_h,
                        target_size_width=out_w,
                        sampling_mode=sampling_mode,
                    )
                else:
                    raise CoreMLConversionError(f"Unsupported Resize mode: {mode}")

            elif op == "MatMul":
                a_var = get_var(ins[0])
                b_var = (
                    mb.const(val=get_const(ins[1]).astype(np.float32))
                    if is_const(ins[1])
                    else get_var(ins[1])
                )
                env[o] = mb.matmul(x=a_var, y=b_var)

            elif op == "Gemm":
                a_var = get_var(ins[0])
                b_var = (
                    mb.const(val=get_const(ins[1]).astype(np.float32))
                    if is_const(ins[1])
                    else get_var(ins[1])
                )
                alpha = float(at.get("alpha", 1.0))
                beta = float(at.get("beta", 1.0))
                trans_a = bool(at.get("transA", 0))
                trans_b = bool(at.get("transB", 0))
                y = mb.matmul(
                    x=a_var, y=b_var, transpose_x=trans_a, transpose_y=trans_b
                )
                if alpha != 1.0:
                    y = mb.mul(x=y, y=mb.const(val=np.float32(alpha)))
                if len(ins) > 2 and ins[2]:
                    c_var = get_var(ins[2])
                    if beta != 1.0:
                        c_var = mb.mul(x=c_var, y=mb.const(val=np.float32(beta)))
                    y = mb.add(x=y, y=c_var)
                env[o] = y

            elif op == "Softmax":
                env[o] = mb.softmax(x=get_var(ins[0]), axis=int(at.get("axis", -1)))

            else:
                raise CoreMLConversionError(
                    f"Unsupported ONNX operator for Core ML conversion: {op}"
                )

        out_val = env[out_name]
        if in_graph_argmax:
            idx = mb.reduce_argmax(
                x=out_val, axis=-1, keep_dims=False, name="argmax_idx"
            )
            val = mb.reduce_max(x=out_val, axes=[-1], keep_dims=False, name="max_prob")
            return idx, val
        return mb.identity(x=out_val, name="output")

    return prog


def _resolve_precision(precision: str):
    import coremltools as ct

    precision = precision.lower()
    if precision == "fp16":
        return ct.precision.FLOAT16, np.float16
    if precision == "fp32":
        return ct.precision.FLOAT32, np.float32
    raise ValueError(f"Unsupported Core ML precision: {precision} (use fp16 or fp32)")


def _convert_single_shape_to_mlmodel(
    onnx_model: Any,
    static_shape: Tuple[int, ...],
    *,
    precision: str = "fp16",
    in_graph_argmax: bool = False,
    deployment_target=None,
):
    import coremltools as ct

    compute_precision, io_dtype = _resolve_precision(precision)
    prog = build_static_mil_from_onnx(
        onnx_model, static_shape, in_graph_argmax=in_graph_argmax
    )
    # Keep float32 input TensorType even under FLOAT16 compute_precision:
    # Core ML still executes internal ops in FP16 on ANE, while avoiding
    # coremltools' temporary fp16->fp32 copy inside MLModel.predict().
    inputs = [ct.TensorType(name="x", shape=static_shape, dtype=np.float32)]
    if in_graph_argmax:
        outputs = [
            ct.TensorType(name="argmax_idx", dtype=np.int32),
            ct.TensorType(name="max_prob", dtype=io_dtype),
        ]
    else:
        outputs = [ct.TensorType(name="output", dtype=io_dtype)]

    if deployment_target is None:
        deployment_target = getattr(ct.target, "macOS14", ct.target.macOS13)

    return ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=deployment_target,
        compute_precision=compute_precision,
        inputs=inputs,
        outputs=outputs,
        skip_model_load=True,
    )


def shape_function_name(shape: Tuple[int, ...]) -> str:
    return "s_" + "x".join(str(int(d)) for d in shape)


def _build_rec_width_map(
    onnx_model: Any,
    channels: int = 3,
    height: int = 48,
    max_width: int = 2048,
) -> Dict[str, int]:
    """Precompute exact width -> timestep lookup table for a rec ONNX model."""
    return {
        str(w): int(trace_output_shape(onnx_model, (1, channels, height, w))[1])
        for w in range(8, max_width + 1)
    }


def _extract_onnx_metadata(onnx_model: Any) -> Dict[str, str]:
    return {prop.key: prop.value for prop in onnx_model.metadata_props}


def build_multifunction_mlpackage(
    onnx_model: Any,
    shapes: Sequence[Tuple[int, ...]],
    out_mlpackage_path: Path,
    *,
    task: str,
    precision: str = "fp16",
    in_graph_argmax: bool = False,
    character: Optional[str] = None,
    source_onnx_name: Optional[str] = None,
    source_onnx_sha256: Optional[str] = None,
) -> Path:
    """Export a hosted-ready Multifunction (or single-shape) .mlpackage.

    Embeds RapidOCR metadata (``character``, bucket list, ``in_graph_argmax``,
    exact ``rec`` width-to-timestep map, and source ONNX provenance) into Core
    ML's native metadata so runtime loading requires zero ``onnx`` import.
    """
    import coremltools as ct

    unique_shapes = list(dict.fromkeys(tuple(int(d) for d in s) for s in shapes))
    if not unique_shapes:
        raise ValueError("shapes must not be empty")

    onnx_meta = _extract_onnx_metadata(onnx_model)
    char_str = character if character is not None else onnx_meta.get("character", "")
    user_meta: Dict[str, str] = {
        "rapidocr_converter_version": CONVERTER_VERSION,
        "rapidocr_coremltools_version": str(getattr(ct, "__version__", "unknown")),
        "rapidocr_min_macos": "15",
        "rapidocr_task": task,
        "rapidocr_precision": precision.lower(),
        "rapidocr_in_graph_argmax": "true" if in_graph_argmax else "false",
        "rapidocr_buckets": json.dumps([list(s) for s in unique_shapes]),
    }
    if source_onnx_name:
        user_meta["rapidocr_source_onnx_name"] = source_onnx_name
    if source_onnx_sha256:
        user_meta["rapidocr_source_onnx_sha256"] = source_onnx_sha256
    if char_str:
        user_meta["character"] = char_str
    if task == "rec":
        sample_c = unique_shapes[0][1]
        sample_h = unique_shapes[0][2]
        max_w = max(2048, max(s[3] for s in unique_shapes))
        user_meta["rapidocr_rec_w_to_t"] = json.dumps(
            _build_rec_width_map(onnx_model, sample_c, sample_h, max_w)
        )

    short_desc = (
        f"RapidOCR Core ML {task} model "
        f"({precision.lower()}, {len(unique_shapes)} static buckets)"
    )

    out_mlpackage_path = Path(out_mlpackage_path)
    out_mlpackage_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{out_mlpackage_path.name}.", dir=str(out_mlpackage_path.parent)
        )
    )
    try:
        if len(unique_shapes) == 1:
            mlmodel = _convert_single_shape_to_mlmodel(
                onnx_model,
                unique_shapes[0],
                precision=precision,
                in_graph_argmax=in_graph_argmax,
            )
            mlmodel.author = "RapidOCR"
            mlmodel.version = CONVERTER_VERSION
            mlmodel.short_description = short_desc
            for k, v in user_meta.items():
                mlmodel.user_defined_metadata[k] = v
            tmp_pkg = tmp_dir / out_mlpackage_path.name
            mlmodel.save(str(tmp_pkg))
        else:
            if not supports_multifunction():
                raise CoreMLConversionError(
                    "Multifunction .mlpackage export requires macOS 15+ and "
                    "coremltools>=8.0 with save_multifunction."
                )
            desc = ct.utils.MultiFunctionDescriptor()
            target = ct.target.macOS15
            for shp in unique_shapes:
                fn_name = shape_function_name(shp)
                mlmodel = _convert_single_shape_to_mlmodel(
                    onnx_model,
                    shp,
                    precision=precision,
                    in_graph_argmax=in_graph_argmax,
                    deployment_target=target,
                )
                pkg_i = tmp_dir / f"{fn_name}.mlpackage"
                mlmodel.save(str(pkg_i))
                desc.add_function(
                    str(pkg_i), src_function_name="main", target_function_name=fn_name
                )
            desc.default_function_name = shape_function_name(unique_shapes[0])
            raw_mf_pkg = tmp_dir / "raw_mf.mlpackage"
            ct.utils.save_multifunction(desc, str(raw_mf_pkg))
            spec = ct.utils.load_spec(str(raw_mf_pkg))
            spec.description.metadata.author = "RapidOCR"
            spec.description.metadata.versionString = CONVERTER_VERSION
            spec.description.metadata.shortDescription = short_desc
            for k, v in user_meta.items():
                spec.description.metadata.userDefined[k] = v
            tmp_pkg = tmp_dir / out_mlpackage_path.name
            ct.utils.save_spec(
                spec,
                str(tmp_pkg),
                weights_dir=str(raw_mf_pkg / "Data" / "com.apple.CoreML" / "weights"),
            )

        if out_mlpackage_path.exists():
            shutil.rmtree(out_mlpackage_path)
        os.replace(str(tmp_pkg), str(out_mlpackage_path))
        return out_mlpackage_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
