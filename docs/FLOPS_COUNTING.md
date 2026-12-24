# Đếm FLOPs

Tiếng Việt | [English](FLOPS_COUNTING_EN.md)

`ExtendedFlopCounterMode` trong `src/shared/flop_counter.py` mở rộng `FlopCounterMode` của PyTorch để ước lượng FLOPs khi inference. Công thức có sẵn của PyTorch được giữ nguyên; phần bổ sung chỉ áp dụng cho từng counter, không thay đổi registry toàn cục.

## Các phép được bổ sung

- Các phép số học từng phần tử, activation, softmax, log-softmax, LayerNorm, sum, mean và L2 norm.
- Native multi-head self-attention; với fused SDPA, bổ sung chi phí scale, softmax và additive mask khi cần, tránh tính lại phép nhân ma trận đã có.
- Bias của convolution và các phép bias, scale trong `addmm`/`baddbmm`.

Handler cụ thể phụ thuộc vào các công thức sẵn có trong phiên bản PyTorch đang chạy.

## Cách tính

Một phép nhân và một phép cộng tính là **2 FLOPs**. Mỗi phép số học scalar, phép so sánh và các hàm như exp, log, sqrt được quy ước là một FLOP. Đây là ước lượng toán học, không phải số instruction GPU.

Với **N** phần tử và **R** hàng được chuẩn hoá:

| Phép toán | Công thức phép toán | FLOPs |
| --- | --- | ---: |
| Cộng, trừ, nhân, chia hoặc ReLU | Ví dụ: \(x+y\) hoặc \(\max(x, 0)\) | N |
| Sigmoid | \(\sigma(x)=1/(1+e^{-x})\) | 4N |
| SiLU | \(x\,\sigma(x)\) | 5N |
| GELU chính xác | \(\frac{x}{2}[1+\operatorname{erf}(x/\sqrt{2})]\) | 5N |
| GELU xấp xỉ tanh | \(\frac{x}{2}[1+\tanh(\sqrt{2/\pi}(x+0.044715x^3))]\) | 9N |
| Softmax | \(e^{x_i-m}/\sum_j e^{x_j-m}\), với \(m=\max_j x_j\) | 5N − 2R |
| Log-softmax | \((x_i-m)-\log\sum_j e^{x_j-m}\) | 5N − R |
| LayerNorm | \(y_i=(x_i-\mu)/\sqrt{\sigma^2+\epsilon}\), có thể thêm \(\gamma y_i+\beta\) | Không affine: 5N + 2R; có weight và bias: 7N + 2R |
| Sum | \(\sum_i x_i\) | N − R |
| Mean | \(\frac{1}{n}\sum_i x_i\) | N |
| L2 vector norm | \(\sqrt{\sum_i x_i^2}\) | 2N |

Attention được tính theo kích thước dense; causal mask và padding mask không làm giảm số phép tính. Các công thức này áp dụng cho inference; fused attention có dropout khác 0 chưa được hỗ trợ.

## Sử dụng

`model.eval()` trước khi đo và dùng batch đại diện:

```python
import torch
from src.shared.flop_counter import ExtendedFlopCounterMode

model.eval()
with torch.no_grad(), ExtendedFlopCounterMode(display=False) as counter:
    output = model(...)

print(counter.get_breakdown())      # FLOPs gốc, bổ sung và tổng
print(counter.get_flop_counts())    # Theo module và toán tử
print(counter.get_unhandled_ops())  # Toán tử chưa có công thức
```

Tổng của module cha đã bao gồm module con, nên không cộng chúng lại. Danh sách toán tử chưa hỗ trợ cũng có thể chứa các phép không phát sinh FLOPs số học, như reshape hoặc lookup.

FAISS, NumPy, PIL, I/O, truyền dữ liệu và các kernel ngoài PyTorch không được tự đếm. Cần kiểm tra toán tử chưa hỗ trợ và chạy lại test trên môi trường đo, vì độ bao phủ phụ thuộc phiên bản PyTorch:

```bash
python -m unittest discover -s tests -p "test_flop_counter.py" -v
```
