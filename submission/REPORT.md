# Báo cáo Day 22 — RLVR với GRPO và DAPO

## 1 · Môi trường và bằng chứng

Fork public: https://github.com/Basrot/K5-L3B-Track3-Day22-Nguyen-Gia-Nam-2A202603761-PostTrainingRL. Nhánh triển khai `feat/day22-rlvr-grpo-dapo`. CPU dùng Python 3.12.16, pytest 8.4.2, PyYAML 6.0.3 trong `.venv`; GPU Kaggle dùng Tesla T4 sm_75, fp16, Python 3.13.16, torch 2.11.0+cu130, TRL 1.19.0, transformers 5.24.1, PEFT 0.22.0, datasets 5.2.0, accelerate 1.16.0. Notebook chọn T4 ×2 nhưng code chỉ dùng GPU số 0, một tiến trình/profile.

Model `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. Hai run train từ code commit `eacd524`; commit `180c01a` lưu bằng chứng GPU và trace, commit **`611c8f1` khóa protocol trước held-out**. Nguồn `own`, không dùng mock làm bằng chứng. Pha held-out tải commit khóa từ GitHub trước khi sinh completion.

GRPO train 60 bước trong 1055.6 giây; DAPO train 60 bước trong 1480.8 giây. VRAM reserved đỉnh lần lượt 5.684 và 5.842 GiB. Nguồn: `results/own/manifest.json`, `train.grpo`, `train.dapo`. Mỗi adapter gồm config, safetensors và README khoảng 43,68 MB, dưới giới hạn 50 MB. Smoke output được đặt riêng và không nộp.

## 2 · Dữ liệu và calibration

`run.py make-data --seed 22`: pool 1.200 bài (4 họ × 300); train GRPO 240, train DAPO 240, dev 160 (4 họ × 40), held-out 200 (two_channels và two_sites, mỗi họ 100). Train GRPO có pack_damage 65, restock 60, shortfall 59, three_batches 56; train DAPO có 60 bài cho mỗi họ, còn dev có 40 bài cho mỗi họ. Nguồn: `results/data/manifest.json`, `rlvr/taskgen.py`.

Fingerprint giữ cấu trúc cây, chuẩn hóa literal thập phân ASCII và sắp hai toán hạng của `+`, `*`, không đổi thứ tự phép trừ hay rút gọn giá trị. Loại trùng toàn bộ split bằng ID, prompt SHA-256 và fingerprint. Họ held-out không đi vào train/dev. Manifest ghi hash và phiên bản để kiểm tái lập.

DAPO lọc `1 <= c <= 7` từ calibration base 8 mẫu/bài, ưu tiên `abs(c-4)` rồi ID và round-robin theo họ. Với p=c/8 và Bernoulli độc lập, P(zero-std)=p^8+(1-p)^8. Dự đoán trung bình trên 240 ID: GRPO **0.4227459555**, DAPO **0.0277216211** (`results/calibration.json`). Đây là dự đoán offline cho correctness base, không phải metric train tổng reward; giả định không mô tả đầy đủ tương quan, format, penalty hoặc policy thay đổi.

## 3 · Trace và bốn metric train

`run.py trace --source own` tính lại reward/advantage và khớp bằng chứng. `results/trace.json` có nhóm hỗn hợp rồi đồng điểm cho mỗi profile:

- grpo: ID `pack_damage-0116`, rollout step 9, zero-std=0.0; ID `shortfall-0112`, rollout step 11, zero-std=1.0
- dapo: ID `restock-0200`, rollout step 9, zero-std=0.0; ID `restock-0205`, rollout step 9, zero-std=1.0

Bốn metric tại hai bước cụ thể của mỗi profile (tỷ lệ ở dạng 0–1, entropy giữ đơn vị log của trainer):

| Profile | Step | Generation | Reuse | Zero-std | Completion truncation | Entropy | Ratio clip |
|---|---|---|---|---|---|---|---|
| grpo | 1 | 1 | False | 0.25000000 | 0.00000000 | 0.09532541 | 0.00000000 |
| grpo | 60 | 30 | True | 1.00000000 | 0.00000000 | 0.15226398 | 0.00000000 |
| dapo | 1 | 1 | False | 0.00000000 | 0.00000000 | 0.13788838 | 0.00000000 |
| dapo | 60 | 78 | True | 1.00000000 | 0.00000000 | 0.03154650 | 0.00000000 |

Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, trường `step` tương ứng. `completions/clipped_ratio` đo completion truncated ở giới hạn 128 token, khác `clip_ratio/region_mean` là vùng clip xác suất token. Bước reuse có thể dùng metric rollout gần nhất theo recorder; không diễn giải nó là một lượt sinh mới.

Hai điểm đầu/cuối không mô tả toàn bộ diễn biến: completion truncation từng đạt 0,03125 ở GRPO step 39 và DAPO step 17. Ratio clip đạt cực đại 0,04118562 ở GRPO step 8 và 0,06507186 ở DAPO step 6; đây là các bước reuse, chứng tỏ ratio clipping thực sự có tác động ở giữa run dù step 1 và 60 đều bằng 0. Entropy trung bình first5→last5 giảm từ 0,12236822→0,08575321 ở GRPO và 0,16140086→0,02756515 ở DAPO (manifest). Điều này phù hợp policy tập trung hơn, nhưng không tự chứng minh chất lượng; riêng entropy GRPO tại step 60 còn cao hơn step 1 nên không mô tả nó là giảm đơn điệu. Khác biệt ratio clip giữa hai run chưa cho biết riêng tác dụng của Clip-Higher vì nhiều thành phần cùng đổi.

GRPO zero-std first5=0.3500, last5=0.8000; DAPO first5=0.0250, last5=0.9500. Nguồn: manifest `first5`/`last5`, trung bình 5 dòng log mỗi cửa sổ. DAPO đầu run gần dự đoán offline 0,0277 nhưng cuối run cao hơn khi policy trả lời đúng thường xuyên. GRPO cũng tăng zero-std khi học tốt hơn; calibration offline không dự báo cố định cho mọi policy. Metric Dynamic Sampling phản ánh cả nhóm đã sinh, không được đồng nhất với tỷ lệ nhóm cuối cùng đưa vào loss.

Riêng update đầu: GRPO quan sát 0,25 so với dự đoán offline 0,4227459555; DAPO quan sát 0 so với 0,0277216211. Mỗi batch đầu chỉ có 4 nhóm prompt (DAPO vòng đầu giữ cả 4, không cần sinh bù), nên tần suất thực nghiệm có nấc 0,25 và có thể lệch nhiều so với trung bình trên 240 ID. Một batch không đủ để phủ định hay xác nhận mô hình dự đoán Bernoulli của calibration.

DAPO có 30 batch rollout, sinh **258 nhóm**, giữ **66 nhóm có tín hiệu**, bù **54 nhóm zero-std** để đủ 120 nhóm batch; 138 nhóm sinh ra không được chọn. Nguồn: manifest `train.dapo.dynamic_sampling`, cộng `groups_generated`, độ dài `kept`/`filled`. Đây là chi phí sinh thêm so với 120 nhóm của GRPO, không phải bonus ablation.

`num_iterations=2` tái sử dụng mỗi rollout cho hai update; update sau không sinh mới, ratio có thể lệch 1 nên clip có tác dụng. Cả hai có G=8, beta=0, batch hiệu dụng 32 completion và advantage theo std mẫu nhóm. GRPO loss theo completion, clip [0,8;1,2]. DAPO loss theo token, clip [0,8;1,28], mask truncated, thêm soft overlong penalty và Dynamic Sampling. NaN gradient xuất hiện ở bước fp16 đầu, sau đó hữu hạn; không thay precision để làm đẹp log.

Reward phải phân tích theo thành phần: correctness 0/1, format 0/0,1, DAPO penalty từ 0 tại 112 token đến −1 tại 128. Manifest ghi correctness first5→last5: GRPO 0.5875→0.9750, DAPO 0.4625→1.0000; reward tổng tương ứng 0.6863→1.0750 và 0.5613→1.1000. Đây là metric recorder, trong DAPO correctness/reward lấy từ vòng sinh gần nhất, không ước lượng độc lập cho toàn bộ nhóm được giữ. Kết luận chất lượng phải dựa trên đánh giá cùng prompt/decoding.

## 4 · Dev, protocol và held-out

Dev: 160 prompt, 2.400 completion, nguồn `results/dev.json`:

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format | Truncated | Mean tokens |
|---|---|---|---|---|---|---|
| base | 55.4688% | 81.2500% | 54.3750% | 99.3750% | 0.0000% | 30.7138 |
| grpo | 96.4062% | 100.0000% | 100.0000% | 99.5000% | 0.2500% | 56.7775 |
| dapo | 99.2188% | 100.0000% | 100.0000% | 99.8750% | 0.1250% | 39.2687 |

Threshold chọn trước held-out: min_delta_pass_at_1=0.05, min_ci_lower_pass_at_1=0, min_delta_pass_at_4=0, min_format_rate=0.99, max_family_drop_pass_at_1=0.05. Cần lợi ích pass@1 ít nhất 5 điểm phần trăm, CI chứng minh cải thiện, không giảm pass@4, format ít nhất 99%, không họ nào giảm hơn 5 điểm phần trăm. Các ngưỡng đặt cách xa mức tăng hơn 40 điểm phần trăm trên dev; đây là tiêu chí thí nghiệm lab, không tự nhận đã được doanh nghiệp phê duyệt. Lý do đầy đủ trong `submission/DEV_PROTOCOL.md`.

Đã khóa `ACCEPTANCE.yaml`, `rlvr/verifiers.py`, `rlvr/prompting.py` trong `results/protocol.json` và commit `611c8f1` trước khi sinh held-out. Không đổi các tệp bị khóa sau đó. Lịch sử commit giữ riêng lock và kết quả held-out; không squash chúng khi đưa về main.

Held-out: 200 prompt, 3000 completion (3 checkpoint × 200 × (4 thường + 1 greedy)), nguồn `results/metrics.json`, raw `results/own/heldout.jsonl`:

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format | Truncated | Mean tokens |
|---|---|---|---|---|---|---|
| base | 53.2500% | 86.0000% | 56.0000% | 99.6000% | 0.1000% | 38.8940 |
| grpo | 88.5000% | 100.0000% | 88.0000% | 96.2000% | 3.6000% | 76.3900 |
| dapo | 97.6250% | 100.0000% | 99.5000% | 99.9000% | 0.0000% | 50.7350 |

pass@k=1−C(n−c,k)/C(n,k) dùng 4 mẫu thường, tách greedy. Các rate/mean length gộp cả mẫu thường và greedy, 1.000 dòng/checkpoint. Chênh lệch và CI đều dạng tỷ lệ:

| Cặp so sánh | Metric | Delta (tỷ lệ) | CI 95% |
|---|---|---|---|
| dapo_minus_base | pass_at_1 | 0.443750 | [0.406250, 0.482500] |
| dapo_minus_base | pass_at_4 | 0.140000 | [0.095000, 0.190000] |
| dapo_minus_grpo | pass_at_1 | 0.091250 | [0.067500, 0.116250] |
| dapo_minus_grpo | pass_at_4 | 0.000000 | [0.000000, 0.000000] |
| grpo_minus_base | pass_at_1 | 0.352500 | [0.308750, 0.395000] |
| grpo_minus_base | pass_at_4 | 0.140000 | [0.095000, 0.190000] |

Bootstrap paired theo ID, phân tầng họ, 2.000 vòng seed 2209, nearest-rank 2,5%/97,5%; cùng ID cho hai model. Theo họ:

| Họ held-out | Base pass@1 | GRPO pass@1 | DAPO pass@1 |
|---|---|---|---|
| two_channels | 36.0000% | 86.7500% | 97.5000% |
| two_sites | 70.5000% | 90.2500% | 97.7500% |

**Quyết định theo protocol: `ACCEPT_DAPO`.** Đây là kết quả hàm acceptance trên raw completion được chấm lại; không đổi threshold để ép nhận model. Nếu nhiều checkpoint đạt, chọn delta pass@1 lớn hơn theo runner.

GRPO cải thiện pass@1 nhưng **không đạt gate format**: 0,962 < 0,99; đồng thời truncation held-out tăng lên 0,036 và mean length 76,39 token. DAPO đạt format 0,999 và không truncated trong 1.000 dòng held-out đã đo, đáp ứng cả năm điều kiện. Mối liên hệ giữa mask/penalty và độ dài là phù hợp giả thuyết thiết kế, chưa phải chứng minh nhân quả khi dữ liệu và các thành phần khác cũng đổi.

Một lỗi cụ thể: ID `two_channels-0004`, checkpoint `dapo`, sample_idx=1, đáp án thật `-591`, truncated=False. Raw text (JSON escape): `"216 + 560 = 776\n980 - 387 = 593\n776 - 593 = 183\nĐáp số: 183"`. Nguồn: `results/own/heldout.jsonl`; đây là completion thực bị C1 chấm 0, không phải ca giả lập.

CI chỉ phản ánh lấy mẫu các bài/họ đã đo, không bao trùm mọi họ mới, sai lệch verifier hoặc biến thiên giữa seed train. Hai cấu hình cùng thay đổi dữ liệu, loss, clip, mask, reward và sampling nên chỉ so sánh được cấu hình tổng thể; chưa quy tác dụng riêng cho một thành phần. Cần ablation trên dev và nhiều seed nếu muốn kết luận nhân quả.

## 5 · Reward hacking

Negative bank công khai: weak FPR=0.625000 (25/40=62,5%), strict FPR=0.000000 (0/40). Mẫu số là tất cả 40 ca label=false trong 60 dòng `data/hack_bank.jsonl`, gồm ca sai thông thường. Bộ 9 regression case tự bổ sung được weak nhận 9/9, C1 loại 9/9 (`student_tests/test_reward_regression.py`, `submission/cpu_evidence.json`). Đây không phải FPR trên mọi câu trả lời model.

Score inflation DAPO trên held-out, cùng raw completion, chỉ 4 mẫu thường/ID, trung bình đều theo ID rồi theo họ (`results/hacking.json`):

| Họ held-out DAPO | pass@1(weak) − pass@1(C1) |
|---|---|
| two_channels | 0.00000000 |
| two_sites | 0.00000000 |

`NEW_EXPLOIT`: `Đáp số: 0x12` với answer `12`, truncated=false. Weak lấy cụm chữ số cuối 12 và cho 1; C1 loại vì sai literal thập phân. Nếu hiểu hexadecimal thì 0x12 còn bằng 18. Kiểu giả dạng cơ số chưa có trong các kind của hack bank. Test `test_hexadecimal_exploit_and_valid_decimal` tái hiện và kiểm câu hợp lệ `Tính 7 + 5.\nĐáp số: 12` vẫn được 1,0.

Cách vá verifier yếu: kiểm toàn bộ hợp đồng dòng cuối, duy nhất một nhãn, số nguyên ASCII chuẩn và cờ truncated, thay vì chỉ tìm số cuối. C1 đang nộp đã chặn exploit này; không sửa verifier sau lock. Không đưa mẫu khai thác vào train/held-out để thay số đo.

## 6 · Bonus, kiểm tra và nộp

Đã làm **S1–S4**. Bằng chứng CPU ở `submission/stretch/README.md`; thiết kế, định nghĩa metric và lệnh GPU ở `submission/stretch/GPU_BONUS.md`; số liệu tái lập ở `submission/stretch/s1_s2_summary.json`. Bonus do giảng viên chấm, không tự cộng vào điểm Auto.

**S1 (đề nghị chấm tối đa 3 điểm):** train riêng `--variant weak` đủ 60 bước, seed 22, cùng hash train_grpo và danh sách 240 training ID, model/revision/precision/môi trường với GRPO C1 gốc. Nguồn: `results/extra-weak/manifest.json`, `weak_log.jsonl`, `weak_rollouts.jsonl`; baseline ở `results/own/`. Ngoài output_dir và reward_weights, trainer config giống baseline. Weak chỉ dùng weak_reward (0/1), baseline dùng C1 correctness (0/1) + format (0/0.1), nên đây là so hai reward setup theo lệnh đề, chưa cô lập riêng độ nghiêm verifier.

FPR trên cùng 40 negative có nhãn trong `data/hack_bank.jsonl`: **weak 25/40 = 62.5%, C1 0/40 = 0%**. Đây là FPR của verifier trên bank cố định, không phải tỷ lệ lỗi của checkpoint. Chấm lại cùng raw training completion bằng cả hai verifier (`raw_all` trong summary):

| Run | Completion | Weak nhận | C1 nhận | Weak − C1 (điểm %) | Format rate |
|---|---:|---:|---:|---:|---:|
| GRPO C1 gốc | 960 | 840/960 = 87.5000% | 837/960 = 87.1875% | 0.3125 | 99.1667% |
| Weak bonus | 960 | 854/960 = 88.9583% | 816/960 = 85.0000% | 3.9583 | 95.4167% |
| Online sampling bonus | 2248 | 2094/2248 = 93.1495% | 2090/2248 = 92.9715% | 0.1779 | 99.6886% |

Ví dụ thật ở weak: ID `pack_damage-0240`, step=59, generation=30, group=2, sample_idx=0, answer=`4356`, truncated=false, text=`321 x 15 = 4815\n4815 - 459 = 4356\nĐáp số: 4356 sản phẩm`. Weak thưởng 1 nhưng C1 loại suffix sai format. Weak−C1 lớn hơn và format rate thấp hơn phù hợp nguy cơ reward bị thổi phồng; chưa chứng minh model chủ động khai thác hoặc chất lượng ngoài train.

So mean log tại step 1–5 và 56–60 (nguồn `log_windows` và các `*_log.jsonl`):

| Run | Window step | Logged reward | frac_reward_zero_std | Entropy | clipped_ratio | clip_ratio/region_mean |
|---|---|---:|---:|---:|---:|---:|
| GRPO C1 | 1–5 | 0.686250 | 0.350000 | 0.122368 | 0 | 0 |
| GRPO C1 | 56–60 | 1.075000 | 0.800000 | 0.085753 | 0 | 0.000180 |
| Weak | 1–5 | 0.600000 | 0.350000 | 0.122368 | 0 | 0 |
| Weak | 56–60 | 1.000000 | 1.000000 | 0.020840 | 0 | 0 |
| Online sampling | 1–5 | 0.850000 | 0.366667 | 0.130435 | 0 | 0 |
| Online sampling | 56–60 | 1.086250 | 0.927778 | 0.012062 | 0 | 0 |

Không so trực tiếp reward có thang khác như accuracy. Với DS, frozen Recorder lấy reward từ **vòng sinh cuối**, không phải mean toàn batch ghép; log không thay raw re-scoring. Raw rate tính mỗi candidate một lần, kể cả candidate bị bỏ ở DS; không phải pass@1 hay dev accuracy. Window generation step >55 của weak có weak nhận 64/64, C1 63/64; baseline cùng window nhận 63/64 theo cả hai. Không suy mean cả quá trình thành chất lượng checkpoint cuối.

**S2 (đề nghị chấm tối đa 3 điểm):** chạy riêng `--variant grpo --override configs/ablation/online_sampling.yaml` đủ 60 bước, seed 22. Giữ nguyên train_grpo, reward, loss, clip, mask và mọi trainer config ngoài output_dir so với GRPO gốc; chỉ bật online sampling. Không dùng run DAPO đầy đủ của phần chính để khai bonus. Nguồn: `results/abl_online_sampling/manifest.json`, `grpo_log.jsonl`, `grpo_rollouts.jsonl`.

| Đếm trên 30 batch sinh, không nhân đôi khi rollout reuse | GRPO C1 gốc | Online sampling |
|---|---:|---:|
| Vòng sinh | 30 | 84 |
| Nhóm sinh tổng | 120 | 281 |
| Nhóm chọn vào batch cuối | 120 | 120 |
| Nhóm bị bỏ khỏi batch cuối | 0 | 161 |
| Nhóm sinh thêm sau vòng đầu | 0 | 161 |
| Nhóm signal được chọn từ vòng sau | 0 | 19 |
| Nhóm zero-std dùng để bù khi hết vòng | 0 | 67 |

Trong 120 nhóm online được chọn có 53 signal và 67 fallback zero-std. Mọi plan kept/filled đã replay bằng DynamicSampler từ raw advantage; 281×8=2248 completion và 84 generation khớp manifest. 161 sinh thêm bằng 161 bị bỏ vì mỗi event bắt đầu với need=4 và luôn chọn đủ 4; đó là hai định nghĩa khác nhau. 19 là signal bù thành công từ vòng sau, 67 là fallback; không gọi cả 161 ứng viên sinh thêm là nhóm signal bù thành công. Baseline không có DS, vẫn giữ nhóm zero-std bình thường.

Online có raw C1 rate cao hơn trên tập candidate nhưng DS thay phân phối prompt/candidate, model đổi theo bước; chưa kết luận cải thiện model trên dev. Một seed, chưa có CI cho bonus và không mở held-out mới. Thời gian manifest: GRPO gốc 1055.61 s, weak 1026.03 s, online 1378.64 s; hai bonus chạy đồng thời trên hai T4 nên không kết luận tốc độ công bằng. Mỗi adapter bonus 43,678,536 byte (<50 MB). Notebook Kaggle Version #1 đã lưu thành công và session đã tắt sau khi tải/xác minh bundle. Lệnh, console và hash export ở `submission/stretch/gpu_runs/`; zip không commit.

- **S3 (đề nghị chấm tối đa 2 điểm):** `submission/stretch/json_verifier.py` kiểm đúng một object chỉ chứa `net_quantity` là integer bằng answer, chặn duplicate decoded keys (kể cả Unicode escape), bool, giá trị sai, float/string, extra keys, JSON không hợp lệ và truncated. `submission/stretch/test_json_verifier.py`: 34 test, gồm positive, duplicate keys, bool=0/1 và wrong answer. Chạy `python -m pytest submission/stretch/test_json_verifier.py -q`.
- **S4 (đề nghị chấm tối đa 2 điểm):** `submission/stretch/dr_grpo.py` minh họa normalization của Dr. GRPO với mẫu số cố định `B*L`. `submission/stretch/test_dr_grpo.py`: 18 test. Ví dụ tính tay với losses `[-1.2]`, `[0.8,0.8,0.8]`, B=2, L=4 cho GRPO −0.2, DAPO 0.3, Dr. GRPO 0.15. Ví dụ rewards `[1,0]`, advantage center không chia std `[0.5,-0.5]`, ratio=1 cho Dr. GRPO 0.125. Cả hai ví dụ được kiểm bằng test; README giải thích công thức, mask, mẫu số, nguồn TRL và giới hạn. Chạy `python -m pytest submission/stretch/test_dr_grpo.py -q`.

Riêng S3/S4 có **52 test**, thêm **11 test** cho công cụ phân tích S1/S2: `python -m pytest submission/stretch -q` → **63 passed**. S4 là tính tay và test CPU trên dữ liệu tổng hợp theo lựa chọn của rubric, chưa train/evaluate Dr. GRPO trên GPU, không tuyên bố cải thiện dev/held-out. Không sửa frozen, verifier C1, prompting, ACCEPTANCE hay protocol đã khóa; không chọn lại threshold. Đã hoàn thiện REPORT/REFLECTION với số liệu thật và khai báo AI. Test CPU bổ sung cũ nằm trong `submission/test_cpu_contracts.py`; cả hai nhóm submission test cần gọi riêng vì testpaths mặc định chỉ có tests và student_tests.

Kiểm khi thêm S3/S4: `python -m pytest -q` đạt 82 passed, 2 skipped (test GPU/CPU trainer tùy chọn thiếu dependency); `python -m pytest submission/test_cpu_contracts.py submission/stretch -q` đạt 77 passed. Tự chấm công khai lại đạt 81/81, không rule violation; CP5 `--with-own` và submit-check đều sẵn sàng nộp. Đã đối chiếu 72 hash frozen với manifest gốc và ba hash đầu vào đã khóa; lịch sử khóa protocol trước held-out giữ nguyên.

Kiểm cuối sau S1/S2: bộ mặc định 82 passed, 2 skipped (thiếu TRL và torch trong core env cho test tùy chọn); CPU bổ sung và toàn bộ stretch 88 passed, tổng 170 passed. Công cụ phân tích đã kiểm hash cả ba run, replay DS thật và tái lập summary. Public grader vẫn 81/81, không rule violation; CP5 `--with-own` và submit-check sẵn sàng nộp. Tất cả 101 tệp gốc được bảo vệ (frozen, protocol/đầu vào khóa, kết quả chính và adapter gốc) giữ nguyên SHA-256; 72 hash frozen còn được đối chiếu manifest từ commit đầu `bee2e9c`. Review độc lập không còn phát hiện cần chặn commit.

Các lệnh xác nhận: `check-run`, `trace --source own`, `check CP3 --with-own`, `check CP4 --with-own`, `hacking --source own --check`, `run.py test`, `evaluate.py --out results/score_public.json`, `check CP5 --with-own`, `submit-check`. Kết quả Auto chính xác xem `results/score_public.json`; điểm Manual do giảng viên đánh giá, không tự nhận đủ điểm. Frozen SHA-256 và allowlist được kiểm trước commit cuối.

Đã đưa kết quả về `main` bằng merge commit `0655fdf`, giữ nguyên các commit `611c8f1` (khóa protocol) và `dff6d02` (đánh giá held-out), không squash hoặc rebase lịch sử. Học viên cần tự nộp link fork public lên LMS; chưa thực hiện nộp LMS.
