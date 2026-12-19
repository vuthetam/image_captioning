"""Inference FLOP estimates extending PyTorch without changing its formulas.

Use under torch.no_grad(), on a few representative batches. The inherited
get_flop_counts() includes the additions, grouped by module and operator.
get_breakdown() separates PyTorch's count from the additions made here.

Convention: multiply and add count separately. Scalar arithmetic, exp, log,
sqrt, erf, tanh and activation comparisons each cost one unit. Attention is
dense: causal/padding masks do not reduce the shapes being charged. These are
explicit mathematical estimates, not GPU instructions or elapsed time.

Only dense inference is covered. Backward, dropout, custom/variable-length
attention kernels, FAISS, NumPy, PIL, I/O and transfers are not fully covered.
get_unhandled_ops() reports floating-point operators without formulas; this
also includes zero-arithmetic operations such as views and embedding lookups.
"""

from collections import Counter
from math import prod

import torch
from torch import Tensor
from torch.utils._pytree import tree_flatten
from torch.utils.flop_counter import FlopCounterMode


def _float_elements(value):
    return value.numel() if isinstance(value, Tensor) and value.is_floating_point() else 0


def _elementwise(*args, out_val=None, **kwargs):
    return _float_elements(out_val)


def _add_sub(*args, out_val=None, alpha=1, **kwargs):
    return _float_elements(out_val) * (1 + int(alpha != 1))


def _sigmoid(*args, out_val=None, **kwargs):
    return 4 * _float_elements(out_val)


def _silu(*args, out_val=None, **kwargs):
    return 5 * _float_elements(out_val)


def _gelu(*args, out_val=None, approximate="none", **kwargs):
    # Exact: x/sqrt(2), erf, +1, x*0.5, multiply. Tanh approximation: 9 units.
    return (9 if approximate == "tanh" else 5) * _float_elements(out_val)


def _softmax_cost(elements, rows, logarithmic=False):
    # Stable softmax: max, subtract, exp, sum, divide. Log-softmax: log + subtract.
    return max(5 * elements - (rows if logarithmic else 2 * rows), 0)


def _softmax(input_tensor, dim, *args, out_val=None, **kwargs):
    elements = _float_elements(out_val)
    width = input_tensor.size(dim) if input_tensor.ndim else 1
    return _softmax_cost(elements, elements // width) if elements else 0


def _log_softmax(input_tensor, dim, *args, out_val=None, **kwargs):
    elements = _float_elements(out_val)
    width = input_tensor.size(dim) if input_tensor.ndim else 1
    return _softmax_cost(elements, elements // width, logarithmic=True) if elements else 0


def _layer_norm(input_tensor, normalized_shape, weight=None, bias=None, *args, out_val=None, **kwargs):
    elements = _float_elements(input_tensor)
    if not elements:
        return 0
    rows = elements // prod(normalized_shape)
    # Mean, center, square, variance, normalize: 5N; epsilon and rsqrt: 2R.
    return (5 + int(weight is not None) + int(bias is not None)) * elements + 2 * rows


def _sum(input_tensor, *args, out_val=None, **kwargs):
    return max(_float_elements(input_tensor) - _float_elements(out_val), 0) if _float_elements(out_val) else 0


def _mean(input_tensor, *args, out_val=None, **kwargs):
    return _float_elements(input_tensor) if _float_elements(out_val) else 0


def _vector_norm(input_tensor, ord=2, *args, out_val=None, **kwargs):
    if ord != 2:
        raise NotImplementedError("Extended FLOP counting supports vector norms only with ord=2.")
    # N squares + (N-R) additions + R square roots.
    return 2 * _float_elements(input_tensor)


def _attention_auxiliary(query, key, attn_mask=None, dropout_p=0.0):
    if dropout_p:
        raise NotImplementedError("Extended attention FLOP counting requires inference dropout_p=0.")
    rows = prod(query.shape[:-1])
    scores = rows * key.size(-2)
    # One scale per score plus stable softmax. Floating additive masks add one.
    return scores + _softmax_cost(scores, rows) + (scores if _float_elements(attn_mask) else 0)


def _cpu_flash_attention(query, key, value, *args, out_val=None, dropout_p=0.0, attn_mask=None, **kwargs):
    if args:
        dropout_p = args[0]
    scores = prod(query.shape[:-1]) * key.size(-2)
    matrix_flops = 2 * scores * (query.size(-1) + value.size(-1))
    return matrix_flops + _attention_auxiliary(query, key, attn_mask, dropout_p)


def _native_attention(query, key, value, embed_dim, num_head, qkv_weight, qkv_bias,
                      proj_weight, proj_bias, mask=None, need_weights=True,
                      average_attn_weights=True, *args, out_val=None, **kwargs):
    if query.ndim != 3 or query.shape != key.shape or query.shape != value.shape:
        raise NotImplementedError("Native MHA FLOP counting requires dense batch-first self-attention.")
    batch, steps, width = query.shape
    elements = batch * steps * width
    rows = batch * num_head * steps
    scores = rows * steps

    # QKV and output projections, followed by QK^T and attention @ V.
    flops = 8 * batch * steps * width**2 + 4 * batch * steps**2 * width
    flops += (3 * int(qkv_bias is not None) + int(proj_bias is not None)) * elements
    flops += scores + _softmax_cost(scores, rows)
    if _float_elements(mask):
        flops += scores
    if need_weights and average_attn_weights:
        flops += scores  # Mean over heads: (H-1) additions and one division.
    return flops


def _new_formulas():
    formulas = {}
    groups = [
        (_elementwise, "mul mul_ div div_ true_divide pow neg abs exp exp2 log log2 log1p sqrt rsqrt "
                       "reciprocal tanh erf relu relu_ clamp_min clamp_min_ clamp_max clamp"),
        (_add_sub, "add add_ sub sub_ rsub"),
        (_sigmoid, "sigmoid sigmoid_"), (_silu, "silu silu_"), (_gelu, "gelu"),
        (_softmax, "_softmax _safe_softmax softmax"), (_log_softmax, "_log_softmax log_softmax"),
        (_layer_norm, "native_layer_norm layer_norm"),
        (_sum, "sum"), (_mean, "mean"), (_vector_norm, "linalg_vector_norm"),
        (_native_attention, "_native_multi_head_attention"),
        (_cpu_flash_attention, "_scaled_dot_product_flash_attention_for_cpu"),
    ]
    for formula, names in groups:
        for name in names.split():
            operator = getattr(torch.ops.aten, name, None)
            if operator is not None:
                formulas[operator] = formula
    return formulas


class ExtendedFlopCounterMode(FlopCounterMode):
    """Per-instance inference additions; PyTorch/global registries stay untouched.

    Registered matmul/convolution formulas remain unchanged. Bias/scaling
    epilogues and fused SDPA softmax/scale costs are added separately. Formula
    lookup is version dependent: rerun coverage checks on the target runtime.
    """

    def __init__(self, depth=2, display=True):
        super().__init__(depth=depth, display=display)
        self._pytorch_operators = frozenset(self.flop_registry)
        self.flop_registry.update({op: formula for op, formula in _new_formulas().items()
                                   if op not in self._pytorch_operators})
        self._pytorch_counts = Counter()
        self._additional_counts = Counter()
        self._unhandled_ops = Counter()

    def __enter__(self):
        self._pytorch_counts.clear()
        self._additional_counts.clear()
        self._unhandled_ops.clear()
        return super().__enter__()

    def _supplement(self, operator, args, kwargs, output):
        name = str(operator)
        elements = _float_elements(output)
        if name in {"aten.addmm", "aten.baddbmm"}:
            beta, alpha = kwargs.get("beta", 1), kwargs.get("alpha", 1)
            return elements * (int(beta != 0) + int(beta not in (0, 1)) + int(alpha != 1))
        if name in {"aten.convolution", "aten._convolution"}:
            return elements if args[2] is not None else 0
        if name in {"aten._scaled_dot_product_efficient_attention", "aten._scaled_dot_product_cudnn_attention"}:
            dropout = args[5] if len(args) > 5 else kwargs.get("dropout_p", 0.0)
            return _attention_auxiliary(args[0], args[1], args[3], dropout)
        if name == "aten._scaled_dot_product_flash_attention":
            dropout = args[3] if len(args) > 3 else kwargs.get("dropout_p", 0.0)
            return _attention_auxiliary(args[0], args[1], dropout_p=dropout)
        if name == "aten._scaled_dot_product_flash_attention_for_cpu":
            dropout = args[3] if len(args) > 3 else kwargs.get("dropout_p", 0.0)
            return _attention_auxiliary(args[0], args[1], kwargs.get("attn_mask"), dropout)
        return 0

    def _count_flops(self, func_packet, out, args, kwargs):
        before = self.flop_counts["Global"].get(func_packet, 0)
        result = super()._count_flops(func_packet, out, args, kwargs)
        counted = self.flop_counts["Global"].get(func_packet, 0) - before

        if func_packet in self._pytorch_operators:
            self._pytorch_counts[func_packet] += counted
            additional = self._supplement(func_packet, args, kwargs, out)
            for parent in set(self.mod_tracker.parents):
                self.flop_counts[parent][func_packet] += additional
        else:
            additional = counted
            if func_packet not in self.flop_registry:
                tensors = tree_flatten((args, kwargs, out))[0]
                if any(isinstance(value, Tensor) and value.is_floating_point() for value in tensors):
                    self._unhandled_ops[str(func_packet)] += 1
        self._additional_counts[func_packet] += additional
        return result

    def get_breakdown(self):
        """Return totals without summing module parents and children twice."""
        pytorch = sum(self._pytorch_counts.values())
        additional = sum(self._additional_counts.values())
        return {"pytorch_flops": pytorch, "additional_flops": additional, "total_flops": pytorch + additional}

    def get_unhandled_ops(self):
        """Unregistered floating-point ops, including zero-arithmetic data movement."""
        return Counter(self._unhandled_ops)
