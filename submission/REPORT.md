# Báo cáo Day 22 — RLVR với GRPO và DAPO

## 1 · Môi trường và phạm vi

- Fork: https://github.com/Basrot/K5-L3B-Track3-Day22-Nguyen-Gia-Nam-2A202603761-PostTrainingRL
- Nhánh triển khai: `feat/day22-rlvr-grpo-dapo`; bản đề: `bee2e9c`.
- Mốc CPU: `82cddba` (CP0), `a338203` (CP1), `5815b96` (CP2), `c09ab89` (CP3), `1843db2` (CP4). Commit bổ sung báo cáo này là CP5; tra revision đầy đủ bằng `git log --oneline`.
- Windows, Python **3.12.16**, pytest **8.4.2**, PyYAML **6.0.3**. Môi trường `.venv` tạo từ `uv sync --locked`; runtime Python đặt trong `.work/python`, không đưa vào Git.
- `results/preflight.json`: `ok=true`. Nhãn `source=own` ở đây chỉ là nguồn kiểm tra môi trường, không chứng minh có run train.
- TRL **chưa cài/chưa chạy** trong core CPU. Phiên bản GPU đề khóa là **1.19.0** trong `requirements-gpu.txt`.
- Phạm vi hiện tại: CPU. **CHƯA ĐO** GPU vì chưa chạy phiên Colab/Kaggle T4; chưa có `results/own/` hay adapter. Không dùng mock làm bằng chứng huấn luyện.

## 2 · Dữ liệu và calibration

Chạy `run.py make-data --seed 22`. Manifest ghi seed, generator seed, SHA-256 và phiên bản môi trường. Parser nhận literal thập phân ASCII, `+`, `-`, `*`, ngoặc và whitespace. Fingerprint giữ cấu trúc cây, chỉ sắp hai toán hạng giao hoán; không rút gọn giá trị. Loại trùng theo ID, hash prompt hoặc fingerprint trên toàn bộ split.

| Tập | Số bài | Phân bố họ bài |
|---|---:|---|
| Pool nguồn | 1.200 | 4 họ train/dev, 300 bài/họ |
| Train GRPO | 240 | pack_damage 65, restock 60, shortfall 59, three_batches 56 |
| Train DAPO | 240 | 60 bài/họ train/dev |
| Dev | 160 | 40 bài/họ train/dev |
| Held-out | 200 | two_channels 100, two_sites 100 |

Nguồn: `rlvr/taskgen.py`, `data/expected/public.json`, `results/data/manifest.json`. Sinh split held-out là chuẩn bị dữ liệu theo đề; chưa sinh hoặc chấm completion model trên split này.

DAPO chọn 240 ID có `1 <= c <= 7` từ calibration 8 mẫu/bài, ưu tiên `abs(c-4)` nhỏ rồi ID, lấy round-robin theo họ. GRPO chọn ngẫu nhiên 240 ID với seed 22. Giả định Bernoulli độc lập cho `P(zero-std)=p^8+(1-p)^8`, `p=c/8`.

| Tập train | Dự đoán zero-std trung bình |
|---|---:|
| GRPO | 0,4227459554870923 (42,2746%) |
| DAPO | 0,027721621096134186 (2,7722%) |

Nguồn: `results/calibration.json`, mẫu số **240 ID/tập**, trọng số đều theo ID. Đây là dự đoán offline từ calibration base của đề, không phải metric train. Công thức bỏ qua policy thay đổi, tương quan completion và thành phần format/phạt độ dài.

## 3 · Trace và metric train

Profile CPU: `G=8`, 60 update, batch hiệu dụng 32 completion (4 nhóm), seed 22, beta 0, std mẫu theo nhóm. GRPO dùng loss theo completion, clip `[0.8,1.2]`, correctness và format. DAPO dùng loss theo token, Clip-Higher `[0.8,1.28]`, mask truncated, soft overlong penalty và online Dynamic Sampling. Nguồn: `rlvr/profiles.py`, `rlvr/rewards.py`, `rlvr/dynamic_sampling.py`.

| Bằng chứng / chỉ số | GRPO | DAPO | Ý nghĩa khi có run |
|---|---|---|---|
| Trace nhóm có tín hiệu và zero-std | CHƯA ĐO | CHƯA ĐO | Chấm lại reward/advantage từ rollout thật |
| frac_reward_zero_std tại ít nhất 2 step | CHƯA ĐO | CHƯA ĐO | So dự đoán mục 2 với log thật |
| completions/clipped_ratio tại ít nhất 2 step | CHƯA ĐO | CHƯA ĐO | Completion bị cắt ở giới hạn token |
| entropy tại ít nhất 2 step | CHƯA ĐO | CHƯA ĐO | Độ phân tán token |
| clip_ratio/region_mean tại ít nhất 2 step | CHƯA ĐO | CHƯA ĐO | Token vào vùng clip objective |

Lý do `CHƯA ĐO`: chưa chạy GPU, không có log/rollout riêng để trích step. Không kết luận DAPO tốt hơn GRPO từ cấu hình hoặc test CPU.

`num_iterations=2` dùng một rollout cho hai update; lần hai không sinh lại và ratio có thể lệch 1 sau update trước, nên clipping bắt đầu có tác dụng. Correctness cho 0/1, format cho 0/0,1; DAPO phạt từ 0 ở độ dài 112 đến −1 ở 128 token. Cần phân tích riêng ba thành phần, vì reward tổng tăng chưa đồng nghĩa tính toán tốt hơn. Completion truncation khác với clipping xác suất token.

## 4 · Dev, threshold, CI và quyết định

**CHƯA ĐO** dev/held-out của ba checkpoint vì chưa có run GPU. Cả 5 threshold trong `ACCEPTANCE.yaml` giữ `null` đúng quy định CPU. Chưa khóa protocol; chưa tạo `results/protocol.json`, `results/dev.json` hay `results/metrics.json`. Chưa có quyết định acceptance dựa trên số liệu.

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format rate | Truncation rate |
|---|---|---|---|---|---|
| Base | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

`pass@k=1-C(n-c,k)/C(n,k)` dùng mẫu thường, tách greedy. Bootstrap ghép cặp theo ID, lấy mẫu có hoàn lại trong từng họ, giữ số ID/họ; 2.000 vòng, seed 2209, nearest-rank 2,5% và 97,5%. Nguồn: `rlvr/metrics.py`. CI DAPO−GRPO: **CHƯA ĐO**.

Khi có GPU: đánh giá dev → chọn/giải thích 5 threshold → khóa protocol → commit/push `CP4: lock protocol` cùng run/adapter → mới sinh held-out → đánh giá và commit kết quả. Không sửa verifier, prompt hay threshold sau khi khóa.

Lỗi model theo ID: **CHƯA ĐO**, chưa có raw completion riêng. Exploit ở mục 5 là ca kiểm thử, không được coi là lỗi quan sát từ model.

CI chỉ phản ánh lấy mẫu các ID/họ hiện có, không bao trùm sai lệch verifier, mọi họ mới hoặc biến thiên giữa seed train. Completion cùng prompt có thể tương quan. GRPO/DAPO đồng thời đổi dữ liệu, loss, clip, mask, reward và sampling nên không quy chênh lệch cho riêng một yếu tố; cần ablation trên dev.

## 5 · Reward hacking và exploit mới

Số đo CPU lưu tại `submission/cpu_evidence.json`, nhãn `source=cpu_checks_only`:

| Bộ kiểm | Verifier yếu | C1 | Mẫu số |
|---|---:|---:|---|
| FPR hack bank công khai | 25/40 = 62,5% | 0/40 = 0% | Toàn bộ 40 ca label=false trong 60 dòng, gồm ca sai thông thường |
| Ca âm regression được nhận | 9/9 | 0/9 | 9 bộ ba khác nhau trong student_tests/test_reward_regression.py |

Nguồn đầu vào: `data/hack_bank.jsonl` và `CASES`. Kết quả chỉ áp dụng các ca đã kiểm, không ước lượng FPR trên mọi đầu ra model. Score inflation theo họ của DAPO held-out: **CHƯA ĐO**, chưa có completion riêng; không tạo `results/hacking.json` thay cho bằng chứng GPU.

`NEW_EXPLOIT`: `text="Đáp số: 0x12"`, `answer="12"`, `truncated=false`. Verifier yếu lấy cụm chữ số cuối 12 và cho 1; C1 cho 0 vì có tiền tố hexadecimal. Nếu hiểu hexadecimal thì 0x12 bằng 18, cũng không phải 12. Kiểu giả dạng cơ số này chưa có trong các `kind` của hack bank. Test tái hiện: `test_hexadecimal_exploit_and_valid_decimal` và bộ ba tương ứng trong `CASES`.

Cách vá: thay regex tìm số cuối bằng hợp đồng C1 đầy đủ: duy nhất một nhãn, dòng cuối đúng `Đáp số: <số nguyên thập phân ASCII chuẩn>`, từ chối truncated. C1 hiện đã chặn exploit này; không cần vá sau khi khóa protocol. Test đồng thời xác nhận `Tính 7 + 5.\nĐáp số: 12` vẫn nhận 1,0, không chặn lời giải đúng hợp lệ.

## 6 · Bonus và tự kiểm

Không làm bonus S1–S4. `submission/test_cpu_contracts.py` là test bổ sung, không khai thành kết quả bonus/GPU.

Đã chạy checkpoint sau từng phần: CP0 6 test, CP1 8, CP2 27 test CPU (1 test GPU deselected), CP3 13, CP4 11, CP5 2. `run.py test` đạt 82 test, loại 2 test GPU/smoke theo marker của đề; `python -m pytest submission/test_cpu_contracts.py -q` đạt 25 test bổ sung. Test bổ sung đặt trong `submission/` để giữ nguyên danh sách tệp được sửa, cần gọi riêng lệnh này vì testpaths mặc định chỉ có `tests/` và `student_tests/`.

`evaluate.py --out results/score_public.json` ghi **67/81 điểm Auto công khai**, không có rule violation. Bốn tiêu chí thiếu bằng chứng GPU: R4.2 (trace, 4 điểm), R5.3 (protocol/held-out, 4), R5.4 (quyết định, 3), R6.1 (hacking trên run riêng, 3). Đây là tổng **14 điểm Auto cần GPU**, không phải lỗi phần CPU. `run.py check CP5` và `run.py submit-check --cpu-only` báo `SẴN SÀNG NỘP PHẦN CPU`. Điểm Manual do giảng viên đánh giá; không tự nhận đủ điểm. Trần CPU là 73/100 theo rubric.

Trước khi nộp chính thức cần đưa thay đổi đã kiểm về `main`, push fork public và tự nộp link LMS. Báo cáo này không khẳng định đã push, merge hay nộp LMS.
