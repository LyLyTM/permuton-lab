# permuton-lab — Sampling entropy of a discrete permuton, exact toy census

Mô hình đồ chơi tự định nghĩa tường minh, lấy cảm hứng từ abstract của
*Lower bounds on the growth of the sampling entropy of a permuton*
(Bowen Li, Balázs Maga; arXiv:2612.37519, nộp 22/12/2026).
**Chỉ đọc abstract** — lab này không tái lập định nghĩa, chứng minh
hay cận dưới của tác giả; mọi định nghĩa dưới đây là của lab, và chỗ
nào kết quả khác khẳng định trong abstract thì khác biệt nằm ở định
nghĩa, không phải bác bỏ bài báo.

## Mô hình

- **Permuton rời rạc**: ma trận khối lượng `k×k` `M`, mọi hàng và cột
  cộng bằng `1/k`. Một điểm được rút bằng cách chọn ô `(i, j)` với
  xác suất `M[i][j]` rồi đặt đều trong ô: `X = (j+U)/k`,
  `Y = (i+V)/k`, `U, V` đều độc lập. Cả hai biên đều đều trên
  `[0, 1]` nên đây là permuton thật, có mật độ hằng từng ô.
- **Pattern mẫu** của `n` điểm: sắp theo `X`, ghi hạng của `Y` —
  hoán vị `σ` của `0..n-1`. `H_n^α` là entropy Rényi bậc `α` của
  phân phối pattern; `D_n = log(n!) − H_n` là **deficit** so với
  pattern đều (độc lập).
- Xác suất pattern **exact**: dãy cột của các điểm đã sắp theo `X`
  không giảm, xác suất `n!·∏(1/k)^{m_j}/m_j!`; cho trước cột, thứ tự
  `Y` được cắt thành `k` đoạn liên tiếp theo băng hàng, trọng số
  `∏ (∏ k·M[i][c_t]) / |đoạn|!`. Cộng trên mọi dãy cột và mọi cách
  cắt; bản exact chạy số nguyên (scale `M` theo mẫu số chung) rồi
  đổi về `Fraction`, bản float cho `n=8`. Kiểm chứng chéo bằng liệt
  kê brute-force điểm có nhãn ở `n` nhỏ và bằng bản tham chiếu
  `Fraction` trực tiếp.

Mọi xác suất là `Fraction` exact khi `n ≤ 7`; float chỉ ở thống kê
tóm tắt và `n=8`. Thư viện chuẩn thuần. Chạy test:
`python3 -m unittest discover -s tests` (16 test, ~3 giây).
Benchmark 8 bảng: `python3 -m benchmarks.bench` (~60 giây).

## Phát hiện chính (số liệu từ benchmark)

- **Đơn điệu Rényi giữ nguyên trong census**: 29 permuton (24 ngẫu
  nhiên hữu tỉ `k=3` kiểu Birkhoff + 5 họ), `n=1..6`,
  `α ∈ {0, 1, 2, ∞}`: **0 vi phạm** `H_n^α` không giảm theo `n`;
  increment nhỏ nhất theo α là 0,693 / 0,451 / 0,325 / 0,182.
  Nhưng ở mô hình mật độ này `α=0` là tầm thường: **support luôn đầy
  `n!`** (cả `n` điểm rơi vào một ô dương với xác suất dương, trong
  ô mọi pattern đều khả thi) nên `H_n^0 = log(n!)` tuyệt đối, kể cả
  đường chéo `k=4`. Entropy support chỉ có nội dung với permuton kỳ
  dị kiểu đơn điệu, thứ lab này không có.
- **Tăng trưởng nhanh hơn hẳn cận dưới trong abstract**: mọi họ ở đây
  có `H_n` cỡ `n log n` trừ deficit tuyến tính — `H_n/log n` tại
  `n=7` là 2,88 (chéo `k=3`) tới 4,38 (độc lập), increment
  `H_{n+1}−H_n` **tăng dần** (chéo `k=3`: 0,451 → 1,292) nhưng luôn
  dưới `log(n+1)`. Cận logarit/tuyến tính của abstract là cho
  permuton tổng quát kể cả kỳ dị; mật độ hằng từng ô thì thớ không
  Dirac ở khắp nơi nên entropy mẫu gần cực đại.
- **Deficit trên điểm tiến chậm về phía thông tin tương hỗ một điểm**:
  `D_n/n` tăng đơn điệu và nằm dưới `I(X;Y)` ở mọi họ đã đo, nhưng
  rất chậm — chéo `k=2`: 0,065 (`n=2`) → 0,301 (`n=8`) so
  `I = log 2 = 0,693`; chéo `k=3`: 0,121 → 0,417 (`n=7`) so
  `I = log 3 = 1,099`; trộn độc lập/chéo `k=3` ε=1/2: 0,025 → 0,079
  so `I = 0,231`. Lab ghi nhận đây là quan sát, không khẳng định
  định lý giới hạn.
- **`I(X;Y)` một mình không quyết định deficit hữu hạn**: census 40
  permuton ngẫu nhiên `k=3`, `n=6`: `I ∈ [0,014; 0,429]`,
  `H_6 ∈ [5,806; 6,560]` (đều là 6,579), tương quan `corr(I, H_6) =
  −0,72`, và tỉ lệ `(D_6/6)/I` trải rộng **[0,053; 0,443]** (trung
  bình 0,223) — cùng một `I` có thể cho deficit chênh nhau nhiều
  lần tùy hình dạng `M`.
- **Họ `k=2` đối xứng tuyệt đối**: `[[a, 1/2−a], [1/2−a, a]]` có
  `H_6(a) = H_6(1/2−a)`, cực đại duy nhất tại độc lập `a=1/4`
  (`H_6 = log 720`), hai đầu `a=0` (phản chéo) và `a=1/2` (chéo)
  bằng nhau `H_6 = 5,135`. Chéo và phản chéo bằng entropy ở mọi `k`
  đã đo (lật `Y`), và **thô hoá không đổi luật**: khối `4×4` gồm hai
  khối `2×2` cho phân phối pattern **bằng hệt** chéo `k=2` (cùng
  mật độ), độc lập `k=2` bằng hệt độc lập `k=3`.
- **Nhất quán biên chỉ đúng cho mẫu con ngẫu nhiên**: trung bình luật
  pattern trên mọi tập con vị trí cỡ `m` bằng hệt luật mẫu tươi cỡ
  `m` (exact), nhưng cố định vị trí X-rank thì lệch thật — giữ 3 điểm
  `X` nhỏ nhất từ `n=5` (trộn ε=1/2, `k=3`): khoảng cách TV tới mẫu
  tươi 3 điểm là `1063/17496 ≈ 0,061`, entropy 1,727 so 1,665; giữ
  vị trí `(0,2,4)` TV ≈ 0,058 nhưng entropy lại thấp hơn (1,592).
  Chọn theo hạng `X` là chọn có thiên lệch, không phải mẫu con.
- **Phổ Rényi tách rộng theo độ phụ thuộc** (`n=6`): độc lập mọi α
  bằng 6,579; chéo `k=2`: `H^0/H^1/H^2/H^∞ = 6,579/5,135/4,761/3,909`;
  chéo `k=3`: `6,579/4,317/3,782/2,703`. Xác suất pattern lớn nhất
  (đồng nhất ở chéo) giảm nhanh: chéo `k=3` từ `5/6` (`n=2`) xuống
  `11723/174960 ≈ 0,067` (`n=6`).

## Giới hạn

Chỉ permuton có mật độ hằng từng ô `k ≤ 4`, `n ≤ 8`; không có
permuton kỳ dị (đơn điệu thật `H_n = 0`, trộn thành phần đường chéo
kỳ dị), không đọc toàn văn để đối chiếu định nghĩa thớ
ngang/dọc hay hằng số cận dưới. Hướng v0.2: trộn kỳ dị + mật độ,
`n` lớn hơn bằng DP subset cho từng pattern, deficit tiệm cận so
`I(X;Y)` bằng mô phỏng có kiểm soát sai số, permuton `k` lớn xấp xỉ
hàm copula trơn.

## English summary

Exact toy census of permuton sampling entropy, inspired only by the
abstract of arXiv:2612.37519. A discrete permuton is a `k×k` mass
matrix with all row/column sums `1/k`; points are uniform inside
their cell, and the pattern of `n` points is the permutation of
Y-ranks in X order. Pattern probabilities are exact Fractions
(integer arithmetic) for `n ≤ 7`, cross-checked against brute-force
enumeration. Findings: Rényi monotonicity in `n` holds with zero
violations across a 29-permuton census for α ∈ {0,1,2,∞}, but
α = 0 is trivial here since density permutons always have full
support `n!`; growth is near-maximal (`n log n` minus a linear
deficit), with deficit per point rising slowly toward the one-point
mutual information (diagonal k=2: 0.301 at n=8 vs I = 0.693) yet
varying by a factor of ~8 at fixed I across a random census;
marginal consistency holds exactly for random subsamples but fails
for fixed X-rank positions (TV ≈ 0.061). Pure standard library;
16 tests, 8 benchmark tables.
