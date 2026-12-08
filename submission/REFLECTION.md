# Phản tư Day 22 — phạm vi CPU

## 1 · Zero-std khi p̂=0,95 và G=8

Giả định 8 Bernoulli độc lập, `P=0.95^8+0.05^8=0.6634204313281248`, khoảng **66,3420%**. Nguồn tính CPU: `submission/cpu_evidence.json`, hàm `zero_std_prob`. Khi tổng reward bằng nhau, mọi `r_i-mean(r)=0`, advantage bằng 0. Với beta=0, nhóm không cung cấp gradient policy objective; điều này không khẳng định momentum/weight decay của toàn trainer bằng 0. Nếu format/phạt độ dài khác nhau thì correctness đồng điểm chưa chắc tổng reward đồng điểm.

`frac_reward_zero_std` thật: **CHƯA ĐO**, chưa chạy GPU. Calibration dự đoán GRPO 42,2746%, DAPO 2,7722% trên 240 ID/tập (`results/calibration.json`), không thay thế log train.

## 2 · Đúng format hay tính đúng hơn?

**CHƯA ĐO**, chưa có completion riêng. Cần báo format rate và `P(đúng | đạt C1)=số completion đúng và đạt C1/số completion đạt C1`; mẫu số 0 thì không xác định. Tính trên cùng split/mode sinh, truyền truncated theo verifier; câu đúng format nhưng truncated vẫn nhận correctness 0. Tách greedy khỏi pass@k.

Format rate tăng nhưng accuracy có điều kiện không tăng gợi ý cải thiện tuân thủ định dạng. Accuracy có điều kiện tăng gợi ý cải thiện trả lời đúng trong nhóm đạt format, nhưng nhóm điều kiện có thể thay đổi thành phần nên chưa đủ kết luận nhân quả. Reward DAPO còn gồm penalty độ dài; phải tách correctness, format và penalty. Test CPU chỉ xác nhận callback/công thức, không chứng minh model cải thiện.

## 3 · Xếp hạng pass@1 và pass@4

pass@1 đo một lần lấy mẫu, pass@4 đo ít nhất một lần đúng trong bốn mẫu. Ví dụ tính tay, hai bài có 4 mẫu/bài: A đúng `[4,0]` cho pass@1=0,5 và pass@4=0,5; B đúng `[1,1]` cho pass@1=0,25 nhưng pass@4=1,0. Đây là ví dụ lý thuyết, không phải run.

Entropy cao có thể giúp khám phá lời giải nhưng cũng làm một lần sinh kém ổn định; không tự chứng minh chất lượng. Entropy và bảng checkpoint thực tế: **CHƯA ĐO**, chưa có log/completion GPU. Cần cùng revision, prompt và decoding khi so.

## 4 · CI, sai số chuẩn và cỡ mẫu

CI DAPO−GRPO có chứa 0: **CHƯA ĐO**, chưa có run; không suy từ fixture mock.

Với accuracy Bernoulli độc lập theo bài, `SE=sqrt(p(1-p)/200)`. Tại p=0,5, SE tối đa khoảng **0,03536** (3,536 điểm phần trăm), nửa CI chuẩn 95% khoảng 6,93 điểm phần trăm. Với hai accuracy độc lập mỗi bên 200 bài, SE tại p=0,5 là 0,05; giả định này không hoàn toàn phù hợp với thiết kế paired của lab.

Paired: đặt `D_i=X_DAPO,i-X_GRPO,i`, `SE≈s_D/sqrt(200)`. Với kết quả nhị phân, nếu q là xác suất bất đồng thì `Var(D)=q-delta^2`, cần ước lượng từ dev. Để nửa CI 95% không quá 0,03, xấp xỉ `N>=1.96^2*Var(D)/0.03^2`: Var(D)≈0,2 cần **854 bài**; cận bảo thủ Var(D)=1 cần **4.269 bài**. Đây là tính toán giả định, không phải số đo lab.

Nếu muốn phát hiện delta=0,03 với power 80%, xấp xỉ chuẩn thay `1.96^2` bằng `(1.96+0.84)^2`: Var(D)≈0,2 cần khoảng **1.743 bài**. Các công thức bỏ qua cấu trúc họ và sai số ước lượng phương sai. pass@1 lab là trung bình 4 mẫu có thể tương quan trong bài, không phải một Bernoulli; bootstrap paired phân tầng trên dữ liệu thật phù hợp hơn phép tính tay giản lược.

## 5 · Kết luận và phép đối chứng

Hai cấu hình đồng thời đổi dữ liệu train, loss, clip, mask, reward và sampling. Chỉ kết luận về cấu hình tổng thể trong điều kiện đo; không quy toàn bộ chênh lệch cho một thành phần.

Đề xuất dev: GRPO đối chứng, giữ revision, seed, 240 ID, prompt, decoding, số update và optimizer; chỉ bật `epsilon_high=0.28` theo `configs/ablation/clip_higher.yaml`. Sau đó thử riêng `online_sampling.yaml`, ghi số nhóm sinh/bỏ/bù, thời gian và token budget. Lặp nhiều seed; nếu cùng số update nhưng token tăng thì phải báo compute khác nhau. Chưa chạy thí nghiệm, không khai bonus.

## 6 · Dấu hiệu reward hacking

Reward train tăng chưa đủ vì model có thể tối ưu lỗ hổng bộ chấm. Cảnh báo: FPR weak cao, khoảng cách weak−C1 trên cùng completion tăng, strict correctness không tăng tương ứng; nhiều số rác/footer, nhãn lặp hoặc sai format. Kiểm thêm truncation/độ dài để thấy tác dụng phụ, nhưng riêng metric này không đủ kết luận hacking.

Bằng chứng CPU: `submission/cpu_evidence.json` ghi weak FPR **25/40=62,5%**, C1 **0/40=0%** trên negative bank công khai; 9 ca regression được weak nhận và C1 loại. Bộ ca thiết kế không cho biết FPR held-out thực tế. FPR/score inflation trên DAPO riêng: **CHƯA ĐO**, chưa có run. Train bằng verifier yếu so với C1 cùng seed là đối chứng đề xuất, chưa làm.

## 7 · RLVR, SFT hay DPO trong thực tế

- **RLVR**: có bộ kiểm đúng/sai đáng tin, rẻ, như số học tồn kho hoặc chương trình có test; tín hiệu là reward tự động. Cần kiểm reward hacking và lỗi verifier.
- **SFT**: có cặp đầu vào–đầu ra chuẩn, như demonstration xử lý nghiệp vụ/định dạng; tín hiệu là câu trả lời mẫu. Có thể dạy format trước RL.
- **DPO**: khó viết verifier tuyệt đối, nhưng có thể so câu nào hữu ích/rõ ràng hơn, như hỗ trợ khách hàng; tín hiệu là cặp chosen/rejected cùng prompt từ preference đáng tin.

Lab có đáp số số nguyên kiểm được nên RLVR phù hợp. C1 kiểm cả đáp số và format. Phần này trình bày khái niệm nền và nội dung repo; chưa có slide bài giảng trong repo để đối chiếu trực tiếp slide 92.

## Khai báo AI

Đã dùng **OpenAI Codex** đọc tài liệu/mã nguồn, phân tích đặc tả, thiết lập môi trường, hỗ trợ viết code CPU CP1–CP5, bổ sung test, chạy kiểm tra, đo số liệu CPU và soạn bản báo cáo/phản tư này. Đây là bản có hỗ trợ AI; học viên cần tự đọc, kiểm lại và giải thích được mọi phần trước khi nộp. Không khai học viên đã tự xác nhận khi chưa có xác nhận đó.

Cách kiểm trong phiên: public test/checkpoint sau từng phần, test bổ sung schema/biên số/state transition, tính lại calibration và FPR từ dữ liệu công khai, kiểm hash frozen và allowlist diff. Không sửa test frozen, hard-code theo fixture/ID hay bịa log/completion GPU. Tính toán lý thuyết có giả định; các mục GPU ghi `CHƯA ĐO`. Bộ chấm công khai không thay hidden test hoặc đánh giá Manual.
