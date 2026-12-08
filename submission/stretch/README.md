# Bonus S3 và S4

Hai bài mở rộng CPU theo RUBRIC.md, không tích hợp vào train hay verifier C1 đã khóa.
Chỉ có dữ liệu tổng hợp để kiểm hợp đồng và tính tay; không dùng held-out để lựa chọn.

## S3 · Verifier JSON

`json_verifier.py::score_json(text, answer, truncated=False)` trả `1.0` hoặc `0.0`.
Hợp đồng được chọn: toàn bộ completion là đúng một JSON object, chỉ có trường
`net_quantity`, giá trị là JSON integer bằng đáp án nguyên. Cho phép whitespace
bao quanh; không cho prose, Markdown fence, trailing text, extra keys, float
(kể cả `12.0`), string, null hay bool. JSON `-0` là integer 0 và hợp lệ.
Truncated luôn bị loại dù JSON vẫn parse được. Metadata của người gọi sai kiểu
gây ValueError, không bị diễn giải thành lỗi của model.

Parser dùng `object_pairs_hook` để phát hiện khóa trùng trước khi dict ghi đè;
so sánh tên khóa sau JSON decode nên `net_\u0071uantity` trùng với `net_quantity`.
Kiểm `type(value) is int`, tránh việc Python nhận bool như int.
NaN/Infinity là extension của Python JSON parser, bị từ chối tường minh.

Ví dụ đáp án 12: `{"net_quantity":12}` đạt 1; `{"net_quantity":99,"net_quantity":12}`
đạt 0. Với đáp án 1, `{"net_quantity":true}` vẫn đạt 0. Negative/zero và đáp án
nguyên lớn cũng có positive test. Đây là định dạng mới minh họa S3, không phải
thay đổi hợp đồng dòng `Đáp số:` của phần chính.

## S4 · Chuẩn hóa loss của Dr. GRPO

Nguồn định nghĩa: [TRL GRPO Trainer, Loss Types](https://huggingface.co/docs/trl/grpo_trainer#loss-types)
(đọc ngày 08/12/2026). Phần Dr. GRPO dùng mẫu số cố định `B * L`, với `B` là
số completion trong batch và `L` là maximum completion length đã chọn trước.
Ở đây batch là một nhóm `G=B`; không mô phỏng phân tán/gradient accumulation.

Đặt `s_it = -min(r_it*A_i, clip(r_it, 1-eps_low, 1+eps_high)*A_i)` là **loss**
token (đã đổi dấu); `m_it` là mask 0/1, `n_i = sum_t m_it`:

- GRPO: `(1/B) * sum_i [sum_t(m_it*s_it)/n_i]`, hàng không token đóng góp 0.
- DAPO trong scalar exercise của lab: `sum_it(m_it*s_it)/sum_i(n_i)`.
- Dr. GRPO: `sum_it(m_it*s_it)/(B*L)`.

`dr_grpo.py::dr_grpo_loss` chỉ thực hiện bước normalization cuối. Dùng
`group_advantages(..., scale='none')` có sẵn nếu muốn center reward mà không
chia std, phù hợp phần loại reward-std scaling của Dr. GRPO. Không tuyên bố
đây là trainer hoàn chỉnh hoặc đã chạy model Dr. GRPO trên GPU.

### Tính tay 1 · Clipping và completion khác độ dài

Chọn `eps_low=eps_high=0.2`, `B=2`, `L=4`, không KL, advantage đã cho là `[1,-1]`:

| Completion | Ratio mỗi token | Advantage | Token loss | Mask |
|---|---|---|---|---|
| 1 | `[1.5]` | +1 | `[-1.2]` | `[1]` |
| 2 | `[0.5,0.5,0.5]` | −1 | `[0.8,0.8,0.8]` | `[1,1,1]` |

Loss dương: `-min(1.5,1.2)=-1.2`; loss âm: `-min(-0.5,-0.8)=0.8`.
Tổng token loss `-1.2+3*0.8=1.2`; số token có mask=1 là 4:

| Cách gộp | Tính tay | Kết quả |
|---|---|---:|
| GRPO | `(-1.2+2.4/3)/2` | −0.2 |
| DAPO | `1.2/4` | 0.3 |
| Dr. GRPO | `1.2/(2*4)` | 0.15 |

Test `test_signed_clipping_and_fixed_length_hand_calculation` dùng hàm clip thật
của lab và đối chiếu cả ba kết quả với số tính tay, bằng `pytest.approx`.

### Tính tay 2 · Không chia reward std

Rewards `[1,0]`, nhóm 2, trung bình 0.5, `scale='none'` cho advantages `[0.5,-0.5]`.
Mọi ratio bằng 1, độ dài vẫn 1 và 3: losses `[-0.5]`, `[0.5,0.5,0.5]`.
Dr. GRPO loss `(-0.5+3*0.5)/(2*4)=0.125`, kiểm bởi
`test_centered_advantages_without_reward_std_scaling`.

Test bổ sung bảo đảm padding không đóng góp, hàng rỗng vẫn nằm trong `B`,
all-zero mask/batch rỗng trả 0, tăng L gấp đôi làm loss giảm một nửa,
và từ chối mask/shape/length/số không hợp lệ. Mọi hàng kể cả padding phải có
độ dài không vượt L. Mẫu số cố định khác DAPO khi số token hoạt động thay đổi;
cỡ gradient phụ thuộc L, nên không suy ra chất lượng model từ ví dụ số học.

## Chạy lại

Từ gốc repo, dùng môi trường CPU của lab:

```bash
python -m pytest submission/stretch/test_json_verifier.py -q
python -m pytest submission/stretch/test_dr_grpo.py -q
python -m pytest submission/stretch -q
```

Riêng S3 có 34 test và S4 có 18 test, tổng **52 passed**. Khi thêm 11 test
phân tích S1/S2, lệnh chạy cả `submission/stretch/` có **63 passed**.
Các test nằm ngoài testpaths mặc định nên cần gọi riêng; `run.py test` và public
grader vẫn kiểm phần chính. Bonus do giảng viên chấm, không tự cộng vào 81 điểm Auto.
S1 và S2 có thí nghiệm GPU riêng; xem [GPU_BONUS.md](GPU_BONUS.md) và REPORT mục 6.
