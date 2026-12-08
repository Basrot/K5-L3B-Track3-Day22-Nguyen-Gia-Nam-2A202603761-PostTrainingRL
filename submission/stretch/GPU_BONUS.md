# S1 · Weak reward và S2 · Online Sampling ablation

## Thiết kế và tái hiện

Baseline là GRPO 60 bước seed 22 đã chạy trước khi khóa protocol,
trong `results/own/grpo_log.jsonl`, `grpo_rollouts.jsonl` và manifest gốc.
Hai run bonus dùng frozen `gpu.run` tại commit
`5f832c0d92f139d2ef10bd71ba7422a0e3cbb001`, cùng seed 22, tập
`results/data/train_grpo.jsonl`, Qwen3.5-2B và revision đã khóa, fp16 trên T4.
Không train hoặc đánh giá lại held-out; không chọn lại threshold.

Chạy từ checkout đã cài `requirements-gpu.txt` và qua preflight:

```bash
python -m gpu.run --action train --variant weak --precision fp16 --seed 22 --steps 60 --run-dir results/extra-weak --adapter-dir adapters/extra-weak
python -m gpu.run --action train --variant grpo --precision fp16 --seed 22 --steps 60 --override configs/ablation/online_sampling.yaml --run-dir results/abl_online_sampling --adapter-dir adapters/abl_online_sampling
```

Phiên Kaggle đặt output riêng ngoài checkout ở `/kaggle/working/t3d22-bonus/`;
cấu trúc tương đối khi tải về giống các lệnh trên. Hai tiến trình chạy đồng thời
trên GPU vật lý 0 và 1 bằng `CUDA_VISIBLE_DEVICES`; mỗi trainer chỉ thấy một T4.
Không dùng thời gian này để kết luận so tốc độ công bằng với baseline chạy riêng.

S1 dùng đúng `--variant weak` của đề: chỉ có `weak_reward` (0/1). Baseline dùng
`correctness_reward` (0/1) cộng `format_reward` (0/0.1). Vì vậy đây là so sánh hai
reward setup theo lệnh bonus, chưa cô lập tác dụng riêng của độ nghiêm verifier:
cả thưởng format cũng bị bỏ. Không so trực tiếp reward train để kết luận accuracy.

S2 dùng nguyên `configs/ablation/online_sampling.yaml`: train_split=grpo,
dynamic_sampling=true, trainer override rỗng. Loss, clip, mask và hai reward
vẫn là GRPO; thay đổi duy nhất về thuật toán là thêm online sampling. Đây không
phải chạy lại DAPO đầy đủ và không thay dữ liệu thành train_dapo.

## Cách kiểm và diễn giải

```bash
python -m pytest submission/stretch/test_gpu_bonus_analysis.py -q
python -m submission.stretch.gpu_bonus_analysis
```

Lệnh thứ hai kiểm hash log/rollout/adapter theo manifest, kiểm coverage 60 step,
chấm lại mọi completion bằng weak và C1, dựng lại các DS offer/take từ advantage
đã ghi và xuất `submission/stretch/s1_s2_summary.json`. Nó không ghi vào protocol
hoặc kết quả của phần chính. Số liệu chính xác và bảng so sánh được ghi ở REPORT
mục 6; cả hai manifest đã được xác minh.

- FPR dùng mọi ca `label=false` của bank có nhãn `data/hack_bank.jsonl`, cùng mẫu
  số cho hai verifier. Đây là thuộc tính của verifier trên bank cố định, không
  phải tỷ lệ lỗi của checkpoint hay bằng chứng model chủ động reward hacking.
- `raw_all`, `raw_first5_steps`, `raw_last5_steps`: tỷ lệ trên raw training
  completions, tính mỗi bản ghi một lần, không nhân thêm khi reuse rollout.
  Hai window là generation step <=5 và >55. Không phải pass@1 hoặc độ chính xác
  dev: model đang đổi theo bước, prompt có thể lặp và DS thay phân phối ứng viên.
- Với DS, raw gồm tất cả ứng viên qua mọi vòng, cả nhóm sau đó bị bỏ. Không
  diễn giải tỷ lệ của tập ứng viên như tỷ lệ của riêng batch đã chọn.
- `log_windows` lấy trung bình log ở step 1–5 và 56–60. Frozen Recorder ghi
  reward từ `self.latest`: ở DS đó là **vòng sinh cuối**, trong khi loss học từ
  batch đã ghép. Do đó logged reward/correctness không phải mean của toàn batch
  được chọn. Log metric của TRL cũng không thay raw re-scoring.
- `groups_discarded = groups_generated - groups_selected`: số nhóm không nằm
  trong batch cuối; nhóm zero-std được dùng làm fallback không bị tính là bỏ.
- `extra_groups_generated`: số nhóm sinh ở các vòng sau vòng đầu, gồm cả nhóm
  bổ sung sau đó không được chọn; không đồng nghĩa với số signal bù thành công.
- `signal_groups_from_extra_rounds`: nhóm signal được chọn đến từ vòng sau.
  `zero_std_filled`: nhóm zero-std đưa lại vào batch khi hết tối đa ba vòng.
- Baseline không có DS: không bỏ/sinh bù nhóm bằng thuật toán; các nhóm zero-std
  vẫn được giữ. Đếm nhóm của nó dựa trên raw rollout, không suy từ mean log.

Các phép đếm là trên generation batch, không nhân đôi do `num_iterations=2`.
Một seed và các số đo train chưa chứng minh ưu thế tổng quát. Nếu muốn kết luận
chất lượng model cần thí nghiệm dev có đối chứng/multiple seeds riêng; không
dùng held-out đã mở để chỉnh protocol hiện tại.
