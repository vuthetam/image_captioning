# FLOP Counting

[Tiếng Việt](FLOPS_COUNTING.md) | English

`ExtendedFlopCounterMode` in `src/shared/flop_counter.py` extends PyTorch's `FlopCounterMode` to estimate inference FLOPs. Existing PyTorch formulas are preserved; additions apply to each counter instance without changing the global registry.

## Added operations

- Elementwise arithmetic, activations, softmax, log-softmax, LayerNorm, sum, mean, and L2 norm.
- Native multi-head self-attention; for fused SDPA, scaling, softmax, and additive mask costs are added where needed without recounting existing matrix multiplication costs.
- Convolution bias and the bias/scaling operations in `addmm`/`baddbmm`.

The handlers used depend on the formulas already available in the running PyTorch version.

## Counting convention

One multiplication and one addition count as **2 FLOPs**. Each scalar arithmetic operation, comparison, and function such as exp, log, or sqrt is assigned one FLOP. These are mathematical estimates, not GPU instruction counts.

For **N** elements and **R** normalization rows:

| Operation | Mathematical formula | FLOPs |
| --- | --- | ---: |
| Addition, subtraction, multiplication, division, or ReLU | For example, \(x+y\) or \(\max(x, 0)\) | N |
| Sigmoid | \(\sigma(x)=1/(1+e^{-x})\) | 4N |
| SiLU | \(x\,\sigma(x)\) | 5N |
| Exact GELU | \(\frac{x}{2}[1+\operatorname{erf}(x/\sqrt{2})]\) | 5N |
| Tanh-approximate GELU | \(\frac{x}{2}[1+\tanh(\sqrt{2/\pi}(x+0.044715x^3))]\) | 9N |
| Softmax | \(e^{x_i-m}/\sum_j e^{x_j-m}\), where \(m=\max_j x_j\) | 5N − 2R |
| Log-softmax | \((x_i-m)-\log\sum_j e^{x_j-m}\) | 5N − R |
| LayerNorm | \(y_i=(x_i-\mu)/\sqrt{\sigma^2+\epsilon}\), optionally followed by \(\gamma y_i+\beta\) | Without affine: 5N + 2R; with weight and bias: 7N + 2R |
| Sum | \(\sum_i x_i\) | N − R |
| Mean | \(\frac{1}{n}\sum_i x_i\) | N |
| L2 vector norm | \(\sqrt{\sum_i x_i^2}\) | 2N |

Attention is counted using dense tensor shapes; causal and padding masks do not reduce the operation count. These formulas cover inference; fused attention with nonzero dropout is not supported.

## Usage

Call `model.eval()` before measurement and use a representative batch:

```python
import torch
from src.shared.flop_counter import ExtendedFlopCounterMode

model.eval()
with torch.no_grad(), ExtendedFlopCounterMode(display=False) as counter:
    output = model(...)

print(counter.get_breakdown())      # Original, additional, and total FLOPs
print(counter.get_flop_counts())    # By module and operator
print(counter.get_unhandled_ops())  # Operators without formulas
```

Parent module totals already include their children, so do not add them together. The list of unhandled operators may also include operations without arithmetic FLOPs, such as reshaping or lookups.

FAISS, NumPy, PIL, I/O, data transfers, and kernels outside PyTorch are not automatically counted. Check unhandled operators and rerun the tests in the measurement environment, since coverage depends on the PyTorch version:

```bash
python -m unittest discover -s tests -p "test_flop_counter.py" -v
```
