# Chuyên đề 2: Mô hình 3 lớp, Chọn ngưỡng Validation & Đánh giá

> Tài liệu mô tả thiết kế mô hình, siêu tham số, chiến lược chọn ngưỡng trên tập `val`, kết quả định lượng trên tập `test` kín, Đường cong học (`Learning Curve`) và cổng kiểm duyệt Promotion Gate đa tiêu chí của hệ thống `SMS-Spam-Detection v0.2.0` (`src/spam_detection/model.py`, `evaluate.py`, `train.py`, `promote.py`, `registry.py`).

---

## 1. Thiết kế Mô hình & Quy tắc Quyết định 3 lớp

### 1.1 Pipeline đặc trưng & 2 mô hình đối chứng (`conf/config.yaml`)
Cả hai mô hình dùng chung đầu vào `TextPreprocessor` + `TfidfVectorizer(max_features=8000, ngram_range=[1, 2], lowercase=true, sublinear_tf=true)`:

| Mô hình | Vai trò | Siêu tham số (`conf/config.yaml`) | Đặc điểm kỹ thuật |
|---|---|---|---|
| **Logistic Regression (`logreg`)** | **Champion (phục vụ API)** | `C = 10.0`, `max_iter = 1000`, `class_weight = "balanced"`, `random_state = 42` | Tối ưu đa lớp multinomial, cân bằng trọng số giữa 3 lớp, xác suất được hiệu chỉnh tốt (`Log Loss = 0.0975`) |
| **Multinomial Naive Bayes (`naive_bayes`)** | **Mô hình đối chứng** | `alpha = 0.1` | Huấn luyện cực nhanh trên ma trận thưa TF-IDF; giả định độc lập từ làm xác suất cực đoan hơn (`Log Loss = 0.1580`) |

### 1.2 Quy tắc ra quyết định 3 lớp theo Ngưỡng Đe dọa (`predict_with_threshold`)
Thay vì dùng `argmax` thuần túy (có nguy cơ gán `ham` khi `P(ham)=0.45`, `P(spam)=0.30`, `P(smishing)=0.25` dù xác suất đe dọa lên tới `55%`), hệ thống áp dụng quy tắc phân tầng rõ ràng:
1. Tính tổng xác suất đe dọa: `P(threat) = P(spam) + P(smishing)`.
2. Nếu `P(threat) >= threshold`: gán lớp đe dọa có xác suất cao hơn (`smishing` nếu `P(smishing) >= P(spam)`, ngược lại `spam`).
3. Nếu `P(threat) < threshold`: gán **`ham`**.

Quy tắc này cho phép điều chỉnh trực tiếp sự đánh đổi giữa **Ham Specificity** (không chặn nhầm tin bình thường) và **Threat Recall** (không bỏ sót spam/smishing) ngay trên tập `val` mà không cần huấn luyện lại.

---

## 2. Kết quả So sánh trên Tập Test Kín (1.365 mẫu, `seed = 42`)

*(Nguồn xác thực: `reports/metrics.json` và `reports/evaluation_report.md`, `run_id = logreg_20261219-081628`, ngưỡng tự chọn trên `val` = `0.60`)*

| Mô hình | **Macro-F1** | Weighted-F1 | Ham Specificity | Spam F1 | Smishing F1 | ROC-AUC (OvR) | **PR-AUC (Macro)** | Log Loss | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prep + TF-IDF + Logistic Regression** | **0.9647** | **0.9743** | **0.9959** | **0.9397** | **0.9598** | **0.9939** | **0.9846** | **0.0975** | **0.9744** |
| Prep + TF-IDF + Multinomial NB | 0.9511 | 0.9648 | 0.9946 | 0.9181 | 0.9413 | 0.9896 | 0.9763 | 0.1580 | 0.9648 |
| *Chênh lệch (LogReg − NB)* | *+0.0136* | *+0.0095* | *+0.0013* | *+0.0216* | *+0.0185* | *+0.0043* | *+0.0083* | *-0.0605* | *+0.0096* |

### Chi tiết từng lớp & Ma trận nhầm lẫn 3×3 của Champion (`logreg`)

| Nhãn thật \ Dự đoán | `ham` | `spam` | `smishing` | Precision | Recall | **F1** | Support |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ham`** | **731** | 2 | 1 | 0.9932 | **0.9959** | **0.9946** | 734 |
| **`spam`** | 5 | **265** | 11 | 0.9364 | 0.9431 | **0.9397** | 281 |
| **`smishing`** | **0** | 16 | **334** | 0.9653 | 0.9543 | **0.9598** | 350 |

- **Phân tích lỗi:**
  - **Lỗi nghiêm trọng nhất (`smishing → ham`) = `0 / 350` (0,0%)**: toàn bộ 350 tin nhắn lừa đảo trên tập test đều bị chặn.
  - **Báo động giả trên tin thường (`ham → spam/smishing`) = `3 / 734` (0,41%)**: Ham Specificity đạt **99,59%**.
  - Phần lớn lỗi còn lại (27/35 lỗi) nằm ở ranh giới ngữ nghĩa giữa `spam` và `smishing` (11 `spam → smishing` và 16 `smishing → spam`), nơi cả hai đều đã bị gắn cờ là tin đe dọa.

![So sánh 2 mô hình 3 lớp và Ma trận nhầm lẫn 3x3](figures/03_model_comparison_and_cm.png)

*Hình 2.1: So sánh hiệu năng 2 mô hình (A) và Ma trận nhầm lẫn 3×3 của Logistic Regression trên tập test kín 1.365 mẫu (B).*

---

## 3. Đường cong ROC One-vs-Rest & Chọn ngưỡng Độc lập trên Tập `val`

`select_best_threshold()` đánh giá 4 ngưỡng `0.30 / 0.40 / 0.50 / 0.60` **chỉ trên tập `val` (1.364 mẫu)** với ràng buộc `min_ham_specificity = 0.98`:

| Ngưỡng đe dọa (`val`) | **Macro-F1** | Ham Specificity | Spam F1 | Smishing F1 | Ham FP | Threat FN | Kết luận |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.30 | 0.9455 | 0.9836 | 0.9097 | 0.9364 | 12 | 2 | Độ nhạy cao nhưng FP gấp 4 lần mốc 0,60 |
| 0.40 | 0.9469 | 0.9877 | 0.9127 | 0.9364 | 9 | 3 | Trung gian |
| 0.50 | 0.9476 | 0.9891 | 0.9127 | 0.9377 | 8 | 3 | Mốc mặc định |
| **0.60** | **0.9504** | **0.9959** | **0.9156** | **0.9403** | **3** | **4** | **Tự động chọn** (cao nhất cả `Macro-F1` lẫn `Ham Specificity`) |

![Đường cong ROC One-vs-Rest và Quét ngưỡng trên tập Val](figures/04_roc_pr_curves_and_threshold.png)

*Hình 2.2: (A) Đường cong ROC One-vs-Rest cho từng lớp (`ham` 0,9994 · `smishing` 0,9948 · `spam` 0,9876; Macro OvR = 0,9939); (B) Quét & tự động chọn ngưỡng `0.60` trên tập `val`.*

---

## 4. Đường cong học 3 lớp (`Learning Curve`)

Đo tự động trong `train.py` bằng `compute_learning_curve()` ở 4 tỷ lệ tập train (`25% / 50% / 75% / 100%`):

| Tỷ lệ tập train | Số mẫu train | Số `spam` | Số `smishing` | **Macro-F1** | Ham Specificity | **PR-AUC (Macro)** |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 1.591 | 328 | 408 | 0.9322 | 0.9932 | 0.9538 |
| 50% | 3.183 | 657 | 816 | 0.9456 | 0.9932 | 0.9660 |
| 75% | 4.774 | 985 | 1.224 | 0.9524 | 0.9959 | 0.9757 |
| **100%** | **6.366** | **1.313** | **1.632** | **0.9647** | **0.9959** | **0.9846** |

![Đường cong học 3 lớp Learning Curve](figures/05_learning_curve.png)

*Hình 2.3: Hiệu năng 3 lớp tăng đều từ 25% đến 100% tập train (`+0,0325` Macro-F1 và `+0,0308` PR-AUC), chứng tỏ bài toán 3 lớp chưa bão hòa dữ liệu và vẫn hưởng lợi rõ rệt khi bổ sung dữ liệu thực tế mới qua `data/incoming/`.*

---

## 5. Quản lý Thực nghiệm (Hydra) & Promotion Gate Đa tiêu chí

- **Hydra (`conf/config.yaml`):** cho phép ghi đè mọi siêu tham số qua dòng lệnh (`python -m spam_detection.train models.logreg.C=1.0 features.max_features=4000`) mà không sửa mã nguồn; lưu snapshot cấu hình từng lần chạy tại `outputs/<ngày>/<giờ>/` và tự động ghi `reports/metrics.json`, `reports/metrics_history.csv` (chuẩn LF tự migrate schema), `reports/confusion_matrix_*.csv`, `reports/evaluation_report.md`.
- **Promotion Gate đa tiêu chí (`promote.py` + `registry.py`):**
  1. Điều kiện 1: `candidate.macro_f1 - production.macro_f1 >= min_delta` (mặc định `0.0`).
  2. Điều kiện 2 (sàn an toàn chống chặn nhầm): `candidate.ham_specificity >= min_ham_specificity` (mặc định `0.95`).
  3. Khi duyệt, `set_production()` sao chép `models/candidates/<run_id>.joblib` → `models/model.joblib` và ghi `models/registry/production.json` bằng **ghi nguyên tử (`tempfile` + `os.replace()`)**, ghi dòng dõi `previous_run_id` vào `history.jsonl` và biên bản quyết định tại `reports/promotions/<run_id>.json`.
  4. **Rollback 1 lệnh:** `python -m spam_detection.promote --run-id <old_run_id> --force`.
