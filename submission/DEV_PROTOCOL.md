# Protocol chọn trên dev trước held-out

Nguồn: `results/dev.json`, 160 prompt, 2.400 dòng raw completion (3 checkpoint × 160 × (4 mẫu thường + 1 greedy)); run `results/own/manifest.json`. Dữ liệu GPU clone code tại `eacd524`. Chưa sinh completion held-out tại thời điểm chọn ngưỡng.

| Checkpoint | pass@1 | pass@4 | Format rate | Truncated | Greedy accuracy |
|---|---:|---:|---:|---:|---:|
| Base | 0.5546875 | 0.8125 | 0.99375 | 0 | 0.54375 |
| GRPO | 0.9640625 | 1 | 0.995 | 0.0025 | 1 |
| DAPO | 0.9921875 | 1 | 0.99875 | 0.00125 | 1 |

CI 95% paired bootstrap cho delta pass@1: GRPO−base `[0.365625, 0.453125]`; DAPO−base `[0.39375, 0.4796875]`; DAPO−GRPO `[0.0125, 0.04375]` với điểm ước lượng 0.028125. Seed bootstrap 2209, 2.000 vòng, phân tầng họ, giữ cặp ID.

## Ngưỡng khóa trong ACCEPTANCE.yaml

| Trường | Giá trị | Lý do chọn trước held-out |
|---|---:|---|
| min_delta_pass_at_1 | 0.05 | Yêu cầu cải thiện có ý nghĩa thực dụng ít nhất 5 điểm phần trăm. Dev tăng trên 40 điểm phần trăm nên không chọn ngưỡng sát kết quả quan sát. Đây là tiêu chí thí nghiệm lab, chưa phải yêu cầu nghiệp vụ đã được doanh nghiệp phê duyệt. |
| min_ci_lower_pass_at_1 | 0 | Cận dưới phải lớn hơn 0, cần bằng chứng cải thiện thay vì chỉ điểm ước lượng dương. Không dùng CI dev để hạ ngưỡng sau khi xem held-out. |
| min_delta_pass_at_4 | 0 | Không đánh đổi xác suất có ít nhất một lời giải đúng trong 4 mẫu để lấy lợi ích pass@1. |
| min_format_rate | 0.99 | Giữ ít nhất 99% câu đạt hợp đồng đầu ra; base/dev đã đạt 99,375%, hai model mới đạt 99,5% và 99,875%. Không nới xuống thấp chỉ để nhận checkpoint. |
| max_family_drop_pass_at_1 | 0.05 | Guardrail cho từng họ: không chấp nhận mất hơn 5 điểm phần trăm dù trung bình tăng; tổng quát hóa sang họ mới vẫn chưa biết. |

Cả hai checkpoint đạt các điều kiện trên dev; điều đó không xác định trước kết quả held-out. Quyết định cuối chỉ tính từ held-out theo protocol đã commit. Nếu không checkpoint nào đạt, giữ base là kết luận hợp lệ.

Khóa bằng `run.py lock-protocol --source own`, commit `CP4: lock protocol` rồi push nhánh trước khi chạy notebook `STAGE="heldout"`. Không đổi `ACCEPTANCE.yaml`, `rlvr/verifiers.py`, `rlvr/prompting.py` sau khóa. Commit lock phải là tổ tiên của commit chứa `results/metrics.json`.
