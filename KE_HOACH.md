# Kế hoạch thực nghiệm (bản làm lại)

Code nằm trong `experiments/`, kết quả ghi vào `results/`, dữ liệu mạng đường đặt ở `data/`. Chạy toàn bộ bằng `run_all.bat`.

Mỗi thí nghiệm kiểm đúng một khẳng định trong bài. Đơn vị thống kê là **một bộ dữ liệu sinh từ một seed**, mỗi cấu hình chạy **30 seed (0–29)**. Đo giờ lặp 5 lần trong cùng một seed rồi lấy trung vị, việc lặp này chỉ để giảm nhiễu đồng hồ, không tính là mẫu thống kê.

## 1. Câu hỏi và giả thuyết

| Mã | Khẳng định trong bài | Giả thuyết cần thấy | Kết quả dùng ở đâu |
|---|---|---|---|
| E1 | Định lý 3.1, 3.2, Mệnh đề 3.4, 3.9 | Sai khác với Clarabel không quá dung sai của nó (khoảng 10⁻⁸). Tiêu chuẩn không vận chuyển đúng 60/60 lần | Một đoạn văn ở mục Correctness |
| E2 | Thuật toán 1 chạy gần tuyến tính | Độ dốc log–log gần 1. KL chính xác (3.9b) khớp Brent đến 10⁻¹⁴. Không tràn số khi λ rất nhỏ | Hình thay Bảng 1 |
| E2s | Ổn định số (log-sum-exp) | Hữu hạn ở mọi mức λ, sai khác với Brent cỡ 10⁻¹⁵ | Một câu |
| E3a | Mệnh đề 4.2, Định lý 4.3, Hệ quả 4.4 ở n = 300 | Cận dưới ≤ OPT ở mọi lần chạy. Khoảng hở chứng nhận ≤ 10⁻³. Đẳng thức 4.3(c) đúng đến 10⁻¹². Bất đẳng thức Bregman đúng 100% | Bảng thay Bảng 2 |
| E3b | Phương pháp mở rộng được theo n | Khoảng hở chứng nhận không tăng đáng kể khi n tăng. Thời gian tăng cỡ n² (do bước O(nm)) | Bảng và hình mới |
| E4 | So với bộ giải chuyên dụng | Cùng độ chính xác nhưng nhanh hơn POT-MM và POT-LBFGSB. Sinkhorn lệch do entropy | Bảng, hình và kiểm định cặp |
| E6 | Độ nhạy | Kết luận không đổi khi β*/βmax ∈ {0,25; 0,5; 0,9} và khi bỏ cận trên (Nhận xét 4.5) | Phụ lục hoặc tài liệu bổ sung |
| E7 | Hội tụ của chứng chỉ, độ chặt của Định lý 4.3(b) | Khoảng hở tỉ lệ với τ. Cận trên biên giảm như √δ (độ dốc ≈ 0,5) | Bảng thay Bảng 3 và hình mới |

## 2. Dữ liệu

| Họ | Mô tả | Tham số |
|---|---|---|
| A | Cung trong [0,10]², cầu trong [−10,0]², chi phí ℓ₁, tách được đúng | — |
| B1 | Chi phí tách được cộng nhiễu σ·med(r⊕s)·ξ, ξ ~ U[0,1] | σ ∈ {0; 0,03; 0,1; 0,3; 1} |
| B2 | ℓ₁ với hai miền chồng nhau một lượng δ | δ ∈ {0; 0,5; 1; 2; 4} |
| C1 | Hai lưới 30×30 nối bởi k cầu, độ dài cạnh ~ U[0,5; 1,5] | k ∈ {1, 2, 4, 8} |
| C2 | Euclid qua K trạm trung chuyển có phí xử lý ~ U[0, 2] | K ∈ {1, 2, 4, 8} |
| D | Mạng đường New York (DIMACS 9), thành phần liên thông mạnh lớn nhất | ρ ∈ {0,05; 0,1; 0,2; 0,4; all} |

Khối lượng là số nguyên trong [50, 149]. Trọng số λᵢ = κ·λ̃ᵢ với λ̃ log-chuẩn (σ = 0,5). κ được chọn bằng chia đôi (dựa vào Mệnh đề 3.11) sao cho β/βmax = 0,5 trên khớp cộng tính. Mỗi bộ sinh từ `SeedSequence([seed, họ, n, tham số])`, nên ai chạy lại cũng ra đúng bộ đó.

Thiết lập σ = δ = 0 và k = K = 1 là tách được theo Mệnh đề 2.2, nên khoảng hở ở đó phải bằng 0 đến độ chính xác máy. Đây là phép kiểm có sẵn.

## 3. Phương pháp so sánh

- **ours**: tối ưu cận dưới (c-biến đổi mềm, L-BFGS-B, τ giảm từ 10⁻¹ đến 10⁻⁴ lần med(C)), rồi giải một bài toán cân bằng bằng `ot.emd`.
- **fit** (khớp cộng tính): rᵢ = trung bình hàng − trung bình chung, sⱼ = trung bình cột. Chứng chỉ có được bằng cách hạ khớp xuống max(rᵢ + sⱼ − Cᵢⱼ).
- **Clarabel** trên (P): giá trị tham chiếu OPT và biên tối ưu, chỉ chạy đến n = 300.
- **POT-MM** (`mm_unbalanced`, KL, reg = 0), **POT-LBFGSB** (`lbfgsb_unbalanced`, reg = 0), **POT-Sinkhorn** (translation invariant, ε = 10⁻²·med(C)). Ba bộ này chỉ giải KL không cận trên với trọng số đều, nên E4 dùng đúng mô hình đó.

Giới hạn cỡ ở E4, do thời gian đo được trên máy thử: LBFGSB đến n = 1000 (khoảng 5 phút mỗi bộ), Clarabel đến n = 300. Ghi rõ điều này trong bài.

Simplex mạng của Agazzotti và cộng sự và ETM của Liu và cộng sự chưa có trong bộ so sánh. Nếu họ công bố mã thì thêm vào `baselines.py`. Nếu không, ghi trong bài là không có mã để so.

## 4. Đại lượng đo

- `cert_gap`: (cận trên − cận dưới) / |cận trên|, khoảng hở được chứng nhận.
- `true_gap`: (cận trên − OPT) / |OPT|, chỉ có khi n ≤ 300.
- `W_rho`: giá trị của Hệ quả 4.4. Theo Định lý 4.3(c), nó phải bằng cận trên trừ giá trị tách được, và `identity_err` đo phần sai lệch.
- `marg_err`: ‖(ū, v̄) − (u*, v*)‖₂ / β̄, so với biên của Clarabel.
- `marg_bound`: √(2δ/μ) / β̄, cận của Định lý 4.3(b).
- `bregman`, `bregman_ok`: vế trái dạng Bregman và việc nó ≤ δ.
- `t`, `t_minorant`, `t_plan`, `memory_MB` (tracemalloc).

## 5. Thống kê

- Mỗi ô trong bảng là **trung vị [phân vị 10%, 90%]** trên 30 seed. Có thêm khoảng tin cậy 95% cho trung vị bằng bootstrap (10 000 lần lấy mẫu, seed cố định) trong các file CSV.
- So thời gian ở E4 bằng **kiểm định Wilcoxon dấu-hạng có cặp** (ghép theo seed) trên log tỉ số thời gian, hiệu chỉnh **Holm** cho nhiều phép so sánh. Báo cáo trung vị tỉ số thời gian kèm khoảng tin cậy bootstrap.
- Các khẳng định dạng "luôn đúng" (cận dưới ≤ OPT, bất đẳng thức Bregman) báo cáo dạng số lần đúng / tổng số lần.
- Mỗi con số trong bài phải ghi rõ là trung vị, phân vị hay cực đại. Việc này sửa luôn lỗi hai số `\MinCertMaxLocal` và `\MinGapMaxLocal` cũ.

## 6. Cách chạy

```bat
cd C:\Paper_UOT
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

:: 1) smoke test, about 2 minutes, results in results\quick
python -m experiments.run --quick --jobs 2
python -m experiments.summarize --quick

:: 2) full run, 30 seeds
python -m experiments.run --exp E1,E2s,E7,E3a,E6 --jobs 8
python -m experiments.run --exp E3b --jobs 6
python -m experiments.run --exp E2,E4 --jobs 4

:: 3) summary: .tex tables, .pdf figures, macros.tex
python -m experiments.summarize
```

Họ D cần file `data\USA-road-d.NY.gr.gz`, tải ở trang DIMACS Challenge 9 (mục USA road networks, bản distance graph). Thiếu file thì chương trình tự bỏ họ D và báo trên màn hình.

Chương trình **chạy tiếp từ chỗ dừng**. Nếu tắt máy giữa chừng, chạy lại đúng lệnh cũ, các bộ đã xong sẽ được bỏ qua. Muốn chạy lại từ đầu một thí nghiệm thì xóa file `results\Exx.jsonl` tương ứng.

E2 và E4 so thời gian giữa các phương pháp, nên chạy với ít tiến trình (`--jobs 4`) để các lõi không tranh nhau. Trong mỗi seed, các phương pháp chạy lần lượt trên cùng một tiến trình, nên phép so cặp vẫn công bằng.

## 7. Ước lượng thời gian

Đo trên máy thử một lõi. Máy i7-13700H của bạn có thể nhanh hơn khoảng 1,5 lần mỗi lõi.

| Thí nghiệm | Số bộ | Thời gian mỗi bộ | Tổng (một lõi) | Với `--jobs` đề xuất |
|---|---|---|---|---|
| E1 | 30 | ~10 s | 5 phút | 1 phút |
| E2 + E2s | 150 | ~10 s | 25 phút | 10 phút |
| E3a | 1380 | ~25 s | ~10 giờ | ~1,5 giờ |
| E3b (300, 1000, 3000) | 900 | 25 s / 30 s / 300 s | ~30 giờ | ~5 giờ |
| E4 | 270 | 20 s / 6 phút / ~10 phút | ~45 giờ | ~10 giờ |
| E6 | 540 | ~25 s | ~4 giờ | 30 phút |
| E7 | 120 | ~3 phút | ~6 giờ | 45 phút |

Tổng cộng khoảng **18 giờ** với cấu hình đề xuất. Nên chạy qua đêm theo thứ tự ở mục 6.

Tùy chọn `--large` thêm n = 10 000 vào E3b. Mỗi bộ khi đó cần khoảng 5 GB RAM và gần một giờ, nên chỉ chạy được `--jobs 2` và mất vài ngày cho 30 seed. Chỉ nên chạy khi thật cần.

## 8. Đưa kết quả vào bài

| File sinh ra | Thay cho |
|---|---|
| `fig_E2.pdf` | Bảng 1 (giữ một câu tóm tắt số liệu) |
| `table_E3a.tex` | Bảng 2 |
| `table_E3b.tex`, `fig_E3b.pdf` | Mới, phần mở rộng theo n |
| `table_E4.tex`, `fig_E4.pdf`, `E4_tests.csv` | Mới, so với bộ giải chuyên dụng |
| `table_E7.tex`, `fig_E7.pdf` | Bảng 3, thêm hình cận và sai số theo δ |
| `table_E6.tex` | Phụ lục hoặc tài liệu bổ sung |
| `macros.tex` | Thay `results/numbers_letters.tex` |

Sau khi có kết quả, gửi lại thư mục `results\summary` để viết lại Mục 5 cho khớp số liệu.

## 9. Kiểm tra trước khi đưa số vào bài

- [ ] `environment.json` có đủ phiên bản thư viện và cấu hình máy.
- [ ] Ở thiết lập tách được (σ = δ = 0, k = K = 1), khoảng hở ≤ 10⁻⁸.
- [ ] `EthreeLBValid` và `EthreeBregmanOK` đạt tuyệt đối (ví dụ 1380/1380).
- [ ] `seeds.json` cho thấy mỗi thí nghiệm đủ 30 seed.
- [ ] Không còn dòng `error` nào trên màn hình khi chạy.
- [ ] Mỗi con số trong Mục 5 ghi rõ là trung vị, phân vị hay cực đại.
