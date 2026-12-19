# ExtendedFlopCounterMode

Tiện ích nằm tại `src/shared/flop_counter.py`. Dùng cho **ước lượng FLOPs inference** trên một batch đại diện; không tự chạy train, inference hoặc sửa mô hình.

```python
import torch
from src.shared.flop_counter import ExtendedFlopCounterMode

model.eval()
with torch.no_grad(), ExtendedFlopCounterMode(display=False) as counter:
    output = model(...)

print(counter.get_total_flops() / 1e9)
print(counter.get_breakdown())
print(counter.get_flop_counts())
print(counter.get_unhandled_ops())
```

- `get_total_flops()`: tổng FLOPs đã gồm phần bổ sung.
- `get_breakdown()`: `pytorch_flops`, `additional_flops`, `total_flops`. Phần gốc là số do các công thức PyTorch hiện có trả về; phần bổ sung gồm handler mới và chi phí phụ bên trong kernel fused.
- `get_flop_counts()`: FLOPs theo module và toán tử, đã gồm phần bổ sung. Tổng module cha chứa các module con; không cộng Global, cha và con lại với nhau.
- `get_unhandled_ops()`: các toán tử có tensor floating-point nhưng chưa có công thức. Danh sách này bao gồm cả view/copy/embedding lookup, nên không đồng nghĩa mọi mục đều thiếu FLOPs số học. FAISS hoặc xử lý ngoài PyTorch không xuất hiện trong danh sách này.

Mỗi counter giữ registry riêng. Không sửa registry toàn cục hoặc công thức gốc của PyTorch. Các số bổ sung được tích luỹ riêng, đồng thời đưa vào tổng theo module. Riêng native MHA trước đây hoàn toàn không được đếm, nên toàn bộ chi phí native MHA thuộc `additional_flops`.

## Quy ước tính

Đây là quy ước toán học công khai của tiện ích, không phải số instruction GPU. Một phép nhân và một phép cộng là hai FLOPs. Mỗi phép toán scalar, exp/log/sqrt/rsqrt/erf/tanh, và phép so sánh trong activation/softmax được quy ước một đơn vị. `pow` là một primitive, không mô phỏng instruction của hàm mũ.

Với `N` phần tử và `R` hàng:

| Phép toán                                 |                                 Chi phí |
| ----------------------------------------- | --------------------------------------: |
| Cộng/trừ/nhân/chia, exp/log, ReLU         | N; cộng/trừ có alpha khác 1 tính thêm N |
| Sigmoid                                   |                                      4N |
| SiLU                                      |                                      5N |
| GELU chính xác dùng erf                   |                                      5N |
| GELU xấp xỉ tanh                          |                                      9N |
| QuickGELU được biểu diễn bằng mul/sigmoid |                                      6N |
| Stable softmax                            |                                 5N − 2R |
| Stable log-softmax                        |                                  5N − R |
| LayerNorm không affine                    |                                 5N + 2R |
| LayerNorm có weight và bias               |                                 7N + 2R |
| Sum reduction                             |                                   N − R |
| Mean reduction                            |                                       N |
| L2 vector norm                            |                                      2N |

LayerNorm được tính theo mean, center, square, mean của variance, cộng epsilon, rsqrt, chuẩn hoá và affine. Công thức đã được đối chiếu với phép viết tường minh bằng các toán tử này. Norm với `ord` khác 2 chưa hỗ trợ và báo lỗi rõ ràng.

## Attention và phép tính fused

- Native MHA dense, batch-first, self-attention: tính Q/K/V projection, output projection, hai phép nhân attention, projection biases, scale và softmax. Nếu trả attention weights trung bình qua heads thì tính thêm phép mean này.
- SDPA GPU đã có công thức nhân ma trận: giữ nguyên công thức, chỉ cộng chi phí scale, softmax và floating additive mask. Không đếm lại phần nhân ma trận.
- CPU flash SDPA: thêm công thức đầy đủ nếu phiên bản PyTorch chưa có; nếu đã có công thức gốc thì chỉ cộng phần phụ.
- Bias và alpha/beta epilogue của addmm/baddbmm, cùng bias convolution, được cộng riêng vì công thức gốc trong môi trường đã kiểm tra chưa tính chúng.
- Attention dùng quy ước dense cho causal/padding masks: không giảm chi phí theo số token bị mask. Scale được quy ước một phép nhân cho mỗi attention score, độc lập với cách kernel vật lý thực hiện scale.
- Dropout trong fused attention phải bằng 0; tiện ích báo lỗi nếu dùng đường được bổ sung với dropout khác 0.

## Phạm vi và giới hạn

Không phải bộ đếm toàn bộ instruction. Top-k, argmax, indexing, lookup, copy và I/O không được quy đổi thành FLOPs số học của mạng. Các phần này vẫn cần đo latency nếu báo cáo thời gian toàn pipeline.

FAISS, NumPy và PIL chạy ngoài dispatcher PyTorch nên không được tự đếm. Custom kernels, variable-length/nested attention, backward hoặc toán tử mới có thể chưa được bao phủ; cần kiểm tra `get_unhandled_ops()` và các kernel thực thi trên môi trường đích.

Đã kiểm tra local với PyTorch 2.6.0+cu124, CPU và GTX 1650, FP32/no_grad. Không đảm bảo mọi kernel/phiên bản mới giữ nguyên cách hạ toán tử. Cần chạy lại test khi đổi môi trường, đặc biệt trước khi báo cáo trên Kaggle.

Tests nhẹ, không cần dữ liệu/model download:

```bash
python -m unittest tests.test_flop_counter -v
```

Audit local còn kiểm tra CLIP Image, CLIP Text và BLIP ITM bằng weights thật đã có sẵn; OpenCLIP chỉ được thử trên cùng lớp triển khai với model thu nhỏ. Kết quả và script audit lưu ở `artifacts/flop_counter_audit/extended_results.json` và `verify_extended.py`. Đây là dữ liệu kiểm tra độ bao phủ, không phải bảng benchmark chính thức.
