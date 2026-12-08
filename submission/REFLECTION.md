# Phản tư Day 22 — run GPU riêng

## 1 · Zero-std với p̂=0,95 và G=8

Với 8 Bernoulli độc lập, P=0.95^8+0.05^8=0.6634204313281248 (66,3420%). Nguồn tính CPU `submission/cpu_evidence.json`. Khi tổng reward đồng nhất, advantage bằng 0, beta=0 nên nhóm không cung cấp gradient policy objective; điều này không nói momentum/weight decay toàn trainer bằng 0. Correctness bằng nhau chưa đảm bảo tổng reward bằng nhau nếu format/penalty khác.

Log thật: GRPO zero-std first5=0.3500, last5=0.8000; DAPO first5=0.0250, last5=0.9500, nguồn manifest train.first5/last5. Không áp trực tiếp p=0,95 cho mọi prompt/policy; DAPO sinh thêm nhóm nên thống kê nhóm sinh khác nhóm chọn cuối. Đề xuất kiểm theo bucket độ khó trên dev qua nhiều thời điểm, giữ cùng decoding để so xác suất dự đoán với tần suất thực.

## 2 · Format hay tính đúng?

Trên cùng held-out, gộp 4 sampled + 1 greedy mỗi prompt, đặt F là sự kiện đạt format C1 theo `parse_final_line(text) is not None`. F chưa loại truncated, đúng với trường `formatted` và format rate của runner. Correctness vẫn dùng verifier C1 đầy đủ và cờ truncated. P(đúng | F)=đúng trong nhóm formatted/số formatted:

| Checkpoint | Đúng trong nhóm đạt format | Đạt format / toàn bộ | P(đúng có kiểm truncated \| F) |
|---|---|---|---|
| base | 538 | 996/1000 | 54.0161% |
| grpo | 884 | 962/1000 | 91.8919% |
| dapo | 980 | 999/1000 | 98.0981% |

Nguồn raw `results/own/heldout.jsonl`. Tỷ lệ này tách với pass@k vốn chỉ dùng sampled. Mẫu số 0 phải ghi không xác định. Format riêng đã cao ở base; đối chiếu các tỷ lệ trên để đánh giá tính đúng trong nhóm hợp format, không coi reward tổng tăng là đủ. Điều kiện hóa format có thể đổi thành phần mẫu nên chưa chứng minh nhân quả; nên phân tích riêng sampled/greedy và cùng tập ID, kèm tỷ lệ truncated. Soft overlong penalty là thành phần khác của DAPO.

Nếu hiểu sự kiện điều kiện là hợp đồng C1 đầy đủ về format và không truncated, cần thêm `truncated=False` vào mẫu số: base vẫn 996, DAPO vẫn 999; GRPO còn 954 vì 8 trong 962 câu parse được đã truncated. Khi đó GRPO có 884/954=92,6625%, thay cho 91,8919% khi chỉ điều kiện hóa format. Cả hai cách tính giữ câu truncated ở correctness 0; bảng trên chủ ý dùng format-only để phân biệt hai thành phần reward.

Trong run này, cải thiện DAPO có bằng chứng chủ yếu ở tính đúng trong nhóm hợp format: từ 54,0161% ở base lên 98,0981%, trong khi format chỉ tăng từ 99,6% lên 99,9%. GRPO còn giảm format xuống 96,2% nhưng accuracy có điều kiện tăng lên 91,8919%. Vì vậy không giải thích lợi ích chỉ bằng việc học nhãn dòng cuối; vẫn giữ giới hạn về việc nhóm điều kiện có thể thay đổi.

## 3 · pass@1 và pass@4

Hai metric có thể xếp hạng khác: ví dụ tính tay hai bài, A đúng [4,0] trong 4 mẫu/bài cho pass@1=0,5 và pass@4=0,5; B đúng [1,1] cho pass@1=0,25 nhưng pass@4=1,0. Đây là ví dụ lý thuyết.

Run thật held-out: base pass@1=0.532500, pass@4=0.860000; GRPO 0.885000/1.000000; DAPO 0.976250/1.000000, nguồn metrics.json. Entropy last5 GRPO=0.085753, DAPO=0.027565, nguồn manifest. Entropy nhỏ không tự chứng minh tốt hơn; nó có thể tăng độ ổn định nhưng giảm đa dạng khám phá. Nên đối chứng trên dev với cùng temperature/seed, không chỉnh decoding theo held-out.

Xếp hạng quan sát: DAPO cao hơn GRPO theo pass@1 nhưng hai model hòa theo pass@4. Metric pass@4 đã bão hòa ở 1,0 nên che khác biệt về độ tin cậy mỗi lần lấy mẫu; entropy DAPO thấp hơn đi cùng độ ổn định pass@1 cao hơn trong run này, chưa cho phép quy nguyên nhân cho entropy.

## 4 · CI, sai số chuẩn và cỡ mẫu

Held-out DAPO−GRPO pass@1 delta=0.091250, CI 95% [0.067500, 0.116250]: **không chứa 0**, nguồn metrics.json, paired bootstrap phân tầng họ, 2.000 vòng seed 2209.

Ước lượng giản lược cho Bernoulli độc lập: SE=sqrt(p(1-p)/200); p=0,5 cho 0,03536 và nửa CI 95% khoảng 0,0693. Hai accuracy độc lập mỗi bên 200 bài cho SE=0,05 tại p=0,5; không áp giả định độc lập này cho paired lab. Trên 200 ID thực, lấy delta mỗi ID từ trung bình 4 mẫu: s_delta/sqrt(200)=0.012301; đây là ước lượng SE giản lược theo ID, chưa thay cho bootstrap phân tầng.

Với paired nhị phân, Var(D)=q−delta² (q là xác suất bất đồng). Để nửa CI 95%≤0,03, N≥1.96² Var(D)/0.03²: giả sử Var(D)=0,2 cần 854 bài, cận bảo thủ Var(D)=1 cần 4.269. Phát hiện delta=0,03 với power 80% dùng (1.96+0.84)² thay 1.96²; Var(D)=0,2 cần khoảng 1.743 bài. Đây là tính toán giả định, bỏ qua cấu trúc họ và sai số ước lượng phương sai. pass@1 là trung bình 4 mẫu có thể tương quan, không phải một Bernoulli. Thí nghiệm kế: ước lượng phương sai trên dev và lặp seed trước khi mở rộng một tập đánh giá mới.

## 5 · Kết luận nhân quả và đối chứng

Quyết định run là `ACCEPT_DAPO` theo threshold đã khóa. Chỉ kết luận cấu hình tổng thể trong điều kiện đo; GRPO/DAPO cùng đổi dữ liệu, loss, clip, mask, reward và sampling. Không quy toàn bộ delta cho Clip-Higher.

Đã chạy riêng online_sampling ở S2 với seed 22 và cùng 240 ID train_grpo: sinh 281 nhóm so với 120 nhóm baseline; xem REPORT mục 6. Run DAPO gốc sinh 258 nhóm, nên cùng update không có nghĩa cùng compute. Đề xuất tiếp theo trên dev: giữ model revision, seed, 240 ID, prompt, decoding, optimizer và số update của GRPO; chỉ bật epsilon_high=0,28 theo configs/ablation/clip_higher.yaml, rồi so với online_sampling. Lặp nhiều seed và báo thời gian/token budget để kết luận; phần Clip-Higher, đánh giá dev bonus và nhiều seed này chưa thực hiện.

## 6 · Reward hacking

Reward train tăng chưa đủ vì model có thể tối ưu lỗ hổng verifier. Cảnh báo: FPR yếu cao, weak−C1 tăng trên cùng completion, strict correctness không tăng tương ứng, số rác/footer, nhãn lặp, sai format; kiểm thêm truncation/length nhưng riêng hai metric này không chứng minh hacking.

Hack bank thật: weak FPR=0.625000, C1=0.000000, mẫu số 40 negative (`results/hacking.json`). Inflation DAPO held-out theo họ: {"two_channels": 0.0, "two_sites": 0.0}; chỉ dùng sampled và trung bình đều theo ID. Chênh lệch verifier không mặc nhiên là bằng chứng model cố tình khai thác khi train. Đã chạy S1: raw train weak có weak−C1=38/960, baseline GRPO C1 là 3/960 (`submission/stretch/s1_s2_summary.json`); weak cũng bỏ thưởng format nên chưa cô lập tác dụng verifier. S2 online sampling có 161 nhóm sinh thêm, 161 nhóm bị bỏ, 19 signal chọn từ vòng sau và 67 fallback zero-std. Đây là số đo train/candidate, không phải dev. Thí nghiệm tiếp theo nên giữ nguyên format reward, chỉ thay verifier, chạy nhiều seed và chấm cả hai bằng C1 trên dev; chưa chạy đối chứng bổ sung đó.

## 7 · Khi nào dùng RLVR, SFT, DPO?

- RLVR: có verifier đúng/sai đáng tin và rẻ, như số học tồn kho hoặc code có test; tín hiệu là reward tự động, cần kiểm reward hacking.
- SFT: có demonstration đầu vào–đầu ra chuẩn, như format nghiệp vụ; tín hiệu là câu trả lời mẫu. Có thể dạy format trước RL.
- DPO: khó viết verifier tuyệt đối nhưng có preference chosen/rejected trên cùng prompt, như câu hỗ trợ khách hàng hữu ích/rõ ràng hơn; cần preference đáng tin.

Lab có đáp số nguyên kiểm được nên RLVR phù hợp, C1 kiểm cả giá trị lẫn format. Phần này trình bày khái niệm nền và tài liệu repo; không giả vờ đã đọc slide 92 khi slide không có trong repo.

## Khai báo AI

Đã dùng OpenAI Codex để đọc yêu cầu/code, hỗ trợ viết code CPU CP1–CP5, bổ sung test, thiết lập môi trường, thao tác Kaggle chạy GPU, tải/kiểm bằng chứng, phân tích dev, chọn ngưỡng thí nghiệm, khóa protocol và soạn báo cáo/phản tư. Với bonus S3/S4, Codex hỗ trợ chọn hợp đồng JSON, viết verifier/test, đối chiếu tài liệu TRL về Dr. GRPO, lập ví dụ tính tay, viết code normalization/test và bổ sung báo cáo. Với S1/S2, Codex hỗ trợ thao tác Kaggle chạy hai thí nghiệm, tải và kiểm hash artifact, viết/test mã chấm lại và replay sampling, phân tích log/raw và cập nhật báo cáo. Đây là bản có hỗ trợ AI; học viên cần tự đọc, kiểm lại, giải thích được mọi phần trước khi nộp. Không khai học viên đã tự xác nhận khi chưa có xác nhận đó.

Cách kiểm trong phiên: checkpoint/public test sau từng phần; hash frozen/allowlist; trace tính lại reward/advantage từ rollout thật; protocol commit trước held-out; chấm lại coverage/raw completions và acceptance; test schema/biên số/state transition; tự chấm công khai và submit-check. Không hard-code fixture/ID, sửa frozen hay bịa số liệu/log/completion. Các phép tính cỡ mẫu ghi rõ giả định. Kết quả Auto không thay hidden test hoặc chấm Manual.
