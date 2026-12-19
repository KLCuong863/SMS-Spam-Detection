# Báo cáo cuối kỳ: Phát hiện tin nhắn SMS Spam & Smishing (3 lớp) — Hệ thống MLOps (IT5414)

- **Repository:** https://github.com/KLCuong863/SMS-Spam-Detection
- **Phiên bản đối chiếu:** `v0.2.0` trên nhánh `feat/cuong-env` (Phân loại 3 lớp `ham` / `spam` / `smishing`, đa nguồn UCI + Mendeley `Dataset_10191.csv` + auto-ingest `data/incoming/`, tiền xử lý 2 tầng `preprocess.py`, chia 3 tập `train/val/test` 70/15/15, Promotion Gate đa tiêu chí, `POST /reload`, 50 test tự động, Docker Compose + Prometheus/Grafana + KS/Chi-square Drift 3 lớp)
- **Ngày hoàn thiện báo cáo chính thức (`v0.2.0`):** 2026-12-19
- **Mục lục bộ báo cáo chuyên đề:** xem [README.md](README.md) (`01_DATA_AND_PREPROCESSING.md`, `02_MODEL_AND_EVALUATION.md`, `03_PIPELINE_AND_ARCHITECTURE.md`, `04_SERVING_MONITORING_CICD.md`)

## Mục lục

1. [Giới thiệu](#1-giới-thiệu)
2. [Dữ liệu, Data Card & Tiền xử lý 2 tầng](#2-dữ-liệu-data-card--tiền-xử-lý-2-tầng)
3. [Mô hình 3 lớp và Huấn luyện](#3-mô-hình-3-lớp-và-huấn-luyện)
4. [Kiến trúc Hệ thống & Thiết kế Pipeline MLOps Đầu-Cuối](#4-kiến-trúc-hệ-thống--thiết-kế-pipeline-mlops-đầu-cuối)
5. [Serving & Hot-Reload](#5-serving--hot-reload)
6. [Chất lượng, Kiểm thử và Giao diện tương tác](#6-chất-lượng-kiểm-thử-và-giao-diện-tương-tác)
7. [Giám sát & Phát hiện Drift 3 lớp](#7-giám-sát--phát-hiện-drift-3-lớp)
8. [Kiểm soát Vòng đời, Promotion Pipeline và Huấn luyện lại Khép kín](#8-kiểm-soát-vòng-đời-promotion-pipeline-và-huấn-luyện-lại-khép-kín)
9. [Pipeline CI/CD và Truyền Artifact](#9-pipeline-cicd-và-truyền-artifact)
10. [Kết quả Demo và Kiểm chứng Tổng hợp](#10-kết-quả-demo-và-kiểm-chứng-tổng-hợp)
11. [Đối chiếu Yêu cầu và Checklist Môn học](#11-đối-chiếu-yêu-cầu-và-checklist-môn-học)
12. [Kết luận & Hướng phát triển](#12-kết-luận--hướng-phát-triển)
13. [Phụ lục & Tài liệu tham khảo](#phụ-lục)

---

## 1. Giới thiệu

- **Bài toán:** Phân loại tự động tin nhắn SMS tiếng Anh thành **3 lớp**: `ham` (tin nhắn bình thường), `spam` (quảng cáo/rác) và `smishing` (tin nhắn lừa đảo SMS chứa đường dẫn giả mạo hoặc số điện thoại/đầu số chiếm đoạt thông tin), kèm phân bố xác suất `probabilities`, độ tin cậy `confidence`, xác suất đe dọa `threat_probability = P(spam) + P(smishing)` và độ trễ suy luận (`latency_ms`). Hệ thống phục vụ đồng thời chế độ thời gian thực (**Online**) và quét hàng loạt (**Batch**), ưu tiên bảo vệ tin nhắn hợp lệ (**Ham Specificity ≥ 99%**) đồng thời không để lọt `smishing`.
- **Mục tiêu môn học (IT5414):** Thiết kế và vận hành trọn vẹn một **Pipeline MLOps đầu-cuối (6 bước khép kín)** lặp lại được và kiểm chứng được — nối liền từ *Nạp đa nguồn & Tiền xử lý 2 tầng → Huấn luyện 3 lớp & Chọn ngưỡng trên `val` → Promotion Gate đa tiêu chí → Atomic Registry → FastAPI Serving (`POST /reload`) → Giám sát Prometheus/Grafana & Drift 3 lớp* — thay vì chỉ tối ưu điểm số mô hình rời rạc.
- **Phạm vi triển khai:** Chạy hoàn toàn trên **CPU** (không yêu cầu GPU), vận hành cục bộ qua môi trường Python 3.11 / `Dockerfile` / `docker-compose.yml` (FastAPI + Prometheus + Grafana) và tự động hóa kiểm thử/build trên GitHub Actions; không triển khai Kubernetes/Airflow phức tạp.
- **Tư liệu đối chiếu:** `README.md`, `CONTRIBUTING.md`, `reports/cleaning_report.json`, `reports/evaluation_report.md`.

---

## 2. Dữ liệu, Data Card & Tiền xử lý 2 tầng

### 2.1 Nguồn đa dữ liệu & Data Card chuẩn
Pipeline tự động tải, kiểm tra toàn vẹn bằng **SHA-256** và hợp nhất **3 nguồn dữ liệu** khai báo trong `conf/config.yaml`:
1. **UCI SMS Spam Collection (`data/raw/SMSSpamCollection`):** 5.574 tin (`4.827 ham`, `747 spam`), tải từ UCI Archive `.zip`.
2. **Mendeley Balanced Spam & Smishing Dataset (`data/raw/Dataset_10191.csv`, DOI `10.17632/vmg875v4xs.1`, CC BY 4.0):** 10.191 tin (`3.397 ham`, `3.397 spam`, `3.397 smishing`), tải trực tiếp zero-auth và xác thực SHA-256 `68f464b4276d...98c33d08e`.
3. **Auto-Ingest Drop-in (`data/incoming/*.{csv,tsv,jsonl}`):** tự động quét mọi file dữ liệu mới được thả vào thư mục `data/incoming/` (chỉ cần 2 cột `label`, `text`) mà không cần sửa mã nguồn.

| Thuộc tính Data Card | Giá trị thực tế kiểm chứng (`reports/cleaning_report.json`) |
|---|---|
| **Tổng đầu vào thô** | **15.765 dòng** (`5.574` UCI + `10.191` Mendeley) — Fingerprint SHA-256: `097f0b3bf817088f...` |
| **Sau làm sạch & khử trùng** | **9.095 tin duy nhất** (`7.376` từ Mendeley, `1.719` bổ sung từ UCI) |
| **Phân bố 3 lớp sạch** | **`ham`: 4.888 (53,74%)** · **`spam`: 1.876 (20,63%)** · **`smishing`: 2.331 (25,63%)** |
| **Chất lượng & Độ sạch** | **0 dòng null/rỗng**, **0 nhãn sai**, **0% trùng lặp giữa `train` / `val` / `test`** |
| **Phân tách đặc trưng** | `has_phone`: smishing **87,34%**, spam **69,99%**, ham **0,16%** · `has_url`: smishing **14,63%**, spam **13,38%**, ham **0,04%** · độ dài trung vị: ham **53**, spam **147**, smishing **150** ký tự |
| **Quyền riêng tư (PII)** | Dữ liệu học thuật công khai; trong vận hành **tuyệt đối không lưu nội dung SMS gốc** vào `logs/requests.jsonl` hay `reports/reference_features.csv` |
| **Thước đo đánh giá chính** | **Macro-F1** (cân bằng đều cả 3 lớp), **Ham Specificity** (chống chặn nhầm tin thật), **Spam F1**, **Smishing F1**, **ROC-AUC (OvR)** và **PR-AUC (Macro)** |

![Phân tích khám phá dữ liệu 3 lớp – phân bố lớp, độ dài ký tự và phân tách đặc trưng](figures/01_class_and_feature_distribution.png)

*Hình 2.1: Phân bố 3 lớp sau làm sạch (A), phân bố độ dài ký tự (B) và mức phân tách 4 đặc trưng giữa `ham`, `spam`, `smishing` (C). Lớp `smishing` nổi bật nhất ở tỷ lệ chứa số điện thoại/đầu số (**87,3%**) và từ khóa khẩn cấp/quảng cáo (**57,8%**), tạo cơ sở định lượng cho lớp chuẩn hóa thực thể trong `TextPreprocessor`.*

### 2.2 Tiền xử lý 2 tầng & Kiểm toán làm sạch (`src/spam_detection/preprocess.py`)
Kiểm toán thực tế phát hiện bộ Mendeley có 22,18% trùng lặp nội bộ, 47,05% trùng nguyên văn với UCI và một số mẫu tăng cường thay từ đồng nghĩa. Nhóm xây dựng **kiến trúc tiền xử lý 2 tầng** để giải quyết dứt điểm trùng lặp và triệt tiêu *training–serving skew*:

1. **Tầng 1 — Làm sạch cấp Dataset (Offline, trước khi `split`, ghi `reports/cleaning_report.json`):**
   - Giải mã HTML entities (`html.unescape`: `&lt;#&gt;` → `<#>`, `&amp;` → `&`), chuẩn hóa Unicode `NFKC`, thu gọn khoảng trắng, loại dòng rỗng/ngắn (`< 2` ký tự) và nhãn ngoài `{"ham", "spam", "smishing"}`.
   - **Khử trùng lặp & xử lý xung đột nhãn thông minh (`conflict_strategy: prefer_more_specific`):**
     - Loại bỏ **6.438 dòng trùng nguyên văn**.
     - Khi cùng một tin nhắn xuất hiện là `uci:spam` (nguồn 2 lớp thô) và `mendeley:smishing` (nguồn 3 lớp chi tiết), hệ thống ưu tiên giữ nhãn chi tiết `smishing` (**196 dòng được tinh chỉnh**).
     - Với xung đột nhãn thực sự (trong cùng nguồn hoặc đụng `ham`), hệ thống loại bỏ hoàn toàn (**232 dòng xung đột bị loại**) để tránh nhiễu nhãn.
2. **Tầng 2 — Chuẩn hóa văn bản theo thực thể (`TextPreprocessor` nhúng trực tiếp trong `sklearn.Pipeline`):**
   - Đặt ngay trước `TfidfVectorizer` trong `Pipeline([("prep", TextPreprocessor), ("tfidf", TfidfVectorizer), ("clf", clf)])`: chuẩn hóa HTML/Unicode và thay thế có cấu hình URL → `__URL__`, Email → `__EMAIL__`, Tiền tệ → `__MONEY__`, SĐT/đầu số → `__PHONE__`, Placeholder (`<#>`, `<TIME>`) → `__PLACEHOLDER__`, Số còn lại → `__NUM__`.
   - Vì `TextPreprocessor` được đóng gói nguyên khối vào `models/model.joblib`, **FastAPI serving tự động thực thi chính xác 100% cùng bộ tiền xử lý như lúc huấn luyện**.

### 2.3 Chiến lược chia 3 tập Train / Val / Test (70 / 15 / 15)
Chia **stratified 3 tập** bằng `split_train_val_test(df, val_size=0.15, test_size=0.15, seed=42)` sau khi đã khử trùng hoàn toàn (kiểm chứng **overlap = 0 / 0 / 0** giữa cả 3 cặp tập):
- **Train (70%):** **6.366 mẫu** (`3.421 ham` / `1.313 spam` / `1.632 smishing`) — huấn luyện mô hình & sinh `reference_features.csv`.
- **Val (15%):** **1.364 mẫu** (`733 ham` / `282 spam` / `349 smishing`) — **chọn ngưỡng đe dọa tối ưu độc lập**, không chạm tập test.
- **Test (15%):** **1.365 mẫu** (`734 ham` / `281 spam` / `350 smishing`) — giữ kín hoàn toàn cho báo cáo cuối và Promotion Gate.

![Làm sạch đa nguồn và chia 3 tập Stratified 70/15/15](figures/02_data_split_and_duplicates.png)

*Hình 2.2: (A) Phễu làm sạch từ 15.765 dòng thô (UCI + Mendeley) xuống 9.095 tin duy nhất (0% overlap); (B) Chia 3 tập Stratified 70/15/15 bảo toàn tỷ lệ 3 lớp `53,7% / 20,6% / 25,6%`.*

### 2.4 Pipeline Dữ liệu & Đồ thị phụ thuộc 3 stage (`dvc.yaml`)

| Stage (`dvc.yaml`) | Lệnh thực thi (`cmd`) | Phụ thuộc (`deps` & `params`) | Đầu ra (`outs` / `metrics`) |
|---|---|---|---|
| **`download`** | `python -m spam_detection.data` | `src/spam_detection/data.py`; `conf/config.yaml:data` | `outs`: `data/raw/SMSSpamCollection`, `data/raw/Dataset_10191.csv` |
| **`preprocess`** | `python -m spam_detection.preprocess` | 2 file thô + `data.py`, `preprocess.py`; `seed`, `val_size`, `test_size`, `data`, `preprocess` | `outs`: `data/processed/{train,val,test}.csv`; `metrics`: `reports/cleaning_report.json` |
| **`train`** | `python -m spam_detection.train` | `data/processed/*.csv` + 7 module `src/spam_detection/*.py`; `features`, `models`, `train`, `promote` | `outs`: `models/model.joblib`; `metrics`: `reports/metrics.json` (`cache: false`) |

*(Ghi chú trung thực: đã định nghĩa chuẩn 3 stage trong `dvc.yaml`; chưa chạy `dvc init`/`dvc repro` sinh `dvc.lock` do máy phát triển chưa cài `dvc`.)*

### 2.5 Kiểm tra dữ liệu & tiền xử lý tự động
- `tests/test_data.py` (7 tests) và `tests/test_preprocess.py` (4 tests) kiểm chứng tự động: đọc đủ 5.574 dòng UCI & 10.191 dòng Mendeley (`@pytest.mark.slow`), tự động quét `data/incoming/*.{csv,jsonl}`, 3-way stratified split rời nhau & tái lập theo `seed=42`, chuẩn hóa token thực thể `__URL__`/`__PHONE__`/`__MONEY__`, khử trùng + tinh chỉnh `uci:spam → smishing`, và serialization `joblib` vòng tròn cho `Pipeline` có `TextPreprocessor`.

---

## 3. Mô hình 3 lớp và Huấn luyện

### 3.1 Hai mô hình và siêu tham số (`conf/config.yaml`)
Dùng chung `TextPreprocessor` (bật đủ 6 chuẩn hóa thực thể) + **TF-IDF** (`max_features=8000`, `ngram_range=[1, 2]`, `lowercase=true`, `sublinear_tf=true`):
- **Champion (`logreg`):** `LogisticRegression(C=10.0, max_iter=1000, class_weight="balanced", random_state=42)`.
- **Mô hình đối chứng (`naive_bayes`):** `MultinomialNB(alpha=0.1)`.
- **Quy tắc ra quyết định 3 lớp theo ngưỡng đe dọa:** tính `P(threat) = P(spam) + P(smishing)`. Nếu `P(threat) >= threshold` thì chọn lớp đe dọa có xác suất cao hơn (`smishing` vs `spam`); ngược lại gán `ham`. Ngưỡng `threshold` được tự động chọn trên tập `val` (`min_ham_specificity >= 0.98`) → **`0.60`**.

### 3.2 Kết quả so sánh 2 mô hình (Tập Test kín 1.365 mẫu, `seed = 42`, ngưỡng chọn trên `val` = `0.60`)

| Mô hình | **Macro-F1** | Weighted-F1 | Ham Specificity | Spam F1 | Smishing F1 | ROC-AUC (OvR) | **PR-AUC (Macro)** | Log Loss | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prep + TF-IDF + Logistic Regression** | **0.9647** | **0.9743** | **0.9959** | **0.9397** | **0.9598** | **0.9939** | **0.9846** | **0.0975** | **0.9744** |
| Prep + TF-IDF + Multinomial NB | 0.9511 | 0.9648 | 0.9946 | 0.9181 | 0.9413 | 0.9896 | 0.9763 | 0.1580 | 0.9648 |

Chi tiết từng lớp của `logreg` trên tập Test kín (`1.365` mẫu):

| Lớp | Precision | Recall | **F1** | Support | Nhận xét lỗi từ Ma trận nhầm lẫn 3×3 |
|---|---:|---:|---:|---:|---|
| **`ham`** | 0.9932 | **0.9959** | **0.9946** | 734 | **731** đúng; chỉ 2 nhầm sang `spam`, 1 nhầm sang `smishing` (Specificity 99,59%) |
| **`spam`** | 0.9364 | 0.9431 | **0.9397** | 281 | **265** đúng; 5 sót sang `ham`, 11 nhầm ranh giới sang `smishing` |
| **`smishing`** | 0.9653 | 0.9543 | **0.9598** | 350 | **334** đúng; **`0` tin lọt sang `ham`** (100% bị chặn!), 16 nhầm ranh giới sang `spam` |

![So sánh hiệu năng 2 mô hình 3 lớp và Ma trận nhầm lẫn 3x3](figures/03_model_comparison_and_cm.png)

*Hình 3.1: Logistic Regression (`class_weight="balanced"`) vượt trội Multinomial Naive Bayes trên mọi chỉ số (`Macro-F1` 0,9647 vs 0,9511; `Log Loss` 0,0975 vs 0,1580). Đáng chú ý nhất: trên 350 tin `smishing` của tập test, **không một tin lừa đảo nào bị phân loại nhầm thành `ham` (0%)**.*

### 3.3 Đường cong ROC One-vs-Rest và Tự động chọn ngưỡng trên tập `val`
`select_best_threshold()` quét các ngưỡng `0.30 / 0.40 / 0.50 / 0.60` **độc lập trên tập `val` (1.364 mẫu)** mà tuyệt đối không nhìn vào tập `test`:

| Ngưỡng đe dọa (`val`) | **Macro-F1** | Ham Specificity | Spam F1 | Smishing F1 | Ham FP | Threat FN | Lựa chọn |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.30 | 0.9455 | 0.9836 | 0.9097 | 0.9364 | 12 | 2 | — |
| 0.40 | 0.9469 | 0.9877 | 0.9127 | 0.9364 | 9 | 3 | — |
| 0.50 | 0.9476 | 0.9891 | 0.9127 | 0.9377 | 8 | 3 | — |
| **0.60** | **0.9504** | **0.9959** | **0.9156** | **0.9403** | **3** | **4** | **Tự động chọn** (`Macro-F1` cao nhất & `Ham Spec >= 0.98`) |

![Đường cong ROC One-vs-Rest và Quét ngưỡng trên tập Validation](figures/04_roc_pr_curves_and_threshold.png)

*Hình 3.2: (A) Đường cong ROC One-vs-Rest cho cả 3 lớp (`ham` AUC 0,9994, `smishing` AUC 0,9948, `spam` AUC 0,9876; Macro OvR 0,9939); (B) Quét ngưỡng trên tập `val` tự động chọn mốc `0.60`, giảm Ham FP từ 12 xuống chỉ còn 3 mà vẫn đạt Macro-F1 cao nhất.*

### 3.4 Đường cong học 3 lớp (Learning Curve)
`compute_learning_curve()` tự động đánh giá `logreg` theo tỷ lệ tập train `25% / 50% / 75% / 100%`:

| Tỷ lệ tập train | Số mẫu train | Số `spam` | Số `smishing` | **Macro-F1** | Ham Specificity | **PR-AUC (Macro)** |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 1.591 | 328 | 408 | 0.9322 | 0.9932 | 0.9538 |
| 50% | 3.183 | 657 | 816 | 0.9456 | 0.9932 | 0.9660 |
| 75% | 4.774 | 985 | 1.224 | 0.9524 | 0.9959 | 0.9757 |
| **100%** | **6.366** | **1.313** | **1.632** | **0.9647** | **0.9959** | **0.9846** |

![Đường cong học 3 lớp Learning Curve](figures/05_learning_curve.png)

*Hình 3.3: Khác với bản 2 lớp UCI cũ bị bão hòa sớm ở 50%, ở bài toán 3 lớp (`ham/spam/smishing`) cả `Macro-F1` (`0,9322 → 0,9647`) lẫn `PR-AUC` (`0,9538 → 0,9846`) đều **tăng đều liên tục tới 100% tập train**, chứng minh việc mở rộng thêm dữ liệu đa nguồn (qua `data/incoming/`) vẫn tiếp tục mang lại giá trị cải thiện thực sự.*

### 3.5 Luồng thực thi 9 bước của Pipeline Huấn luyện (`train.py` & Hydra)
Mỗi lần chạy `python -m spam_detection.train` (hoặc override Hydra CLI như `models.logreg.C=1.0 features.max_features=4000`), `run(cfg)` thực thi khép kín 9 bước:
1. **Nạp cấu hình (Hydra):** đọc `conf/config.yaml` và lưu snapshot config vào `outputs/<YYYY-MM-DD>/<HH-MM-SS>/`.
2. **Tự động nạp đa nguồn & làm sạch (`run_preprocess`):** tải/đọc UCI + Mendeley (xác thực SHA-256) + auto-scan `data/incoming/`, khử trùng, chia `70/15/15` (`train`/`val`/`test`), xuất `reports/cleaning_report.json`.
3. **Tạo mốc tham chiếu Drift ẩn danh:** lưu 5 cột đặc trưng số + nhãn 3 lớp của 6.366 mẫu train vào `reports/reference_features.csv` (**0% raw SMS**).
4. **Huấn luyện qua `sklearn.Pipeline`:** với từng `name ∈ {logreg, naive_bayes}`, `build_pipeline()` đóng gói `TextPreprocessor → TfidfVectorizer → clf` và chỉ `fit` trên `train_df`.
5. **Tự động chọn ngưỡng trên `val`:** `select_best_threshold()` chọn ngưỡng tối ưu (`0.60`) trên `val_df`, không chạm `test_df`.
6. **Đánh giá 3 lớp trên `test` & ghi lịch sử:** tính đủ 11 nhóm chỉ số (gồm `per_class`, 3×3 CM, `roc_auc_ovr`, `pr_auc_macro`, `log_loss` căn chuẩn thứ tự `LABELS`), xuất `confusion_matrix_*.csv`, append `metrics_history.csv` (chuẩn LF tự migrate cột) và tùy chọn W&B fallback an toàn.
7. **Tính Đường cong học (`compute_learning_curve`):** đo `25%/50%/75%/100%` tập train.
8. **Đóng gói ứng viên & Promotion Gate đa tiêu chí:** lưu `models/candidates/<run_id>.{joblib,json}` (kèm `labels`, `threshold`, `data_fingerprint`), đưa qua `evaluate_and_promote()` kiểm tra đồng thời `macro_f1 >= prod + min_delta` **VÀ** `ham_specificity >= 0.95`; chỉ ghi đè nguyên tử (`os.replace`) `models/model.joblib` & `production.json` khi đạt đủ 2 điều kiện.
9. **Xuất báo cáo tổng hợp:** ghi `reports/metrics.json` và tự động sinh `reports/evaluation_report.md` (đẩy thẳng lên GitHub Actions Job Summary).

---

## 4. Kiến trúc Hệ thống & Thiết kế Pipeline MLOps Đầu-Cuối

Trọng tâm kỹ thuật của dự án là **Pipeline MLOps khép kín gồm 6 bước vận hành chính**, trong đó mọi chuyển giao giữa các bước đều đi qua **artifact định danh rõ ràng**, kiểm soát bởi lớp tái lập/phiên bản (`Git`, `Hydra`, `dvc.yaml` 3 stage, `SHA-256`) và bảo vệ bởi các cổng kiểm chứng tự động.

![Luồng Pipeline MLOps v0.2.0 đầu-cuối 6 bước](figures/09_mlops_pipeline_lifecycle.png)

*Hình 4.1: Luồng Pipeline MLOps v0.2.0 đọc từ trái sang phải qua 6 bước vận hành chính — (1) Nạp đa nguồn & Làm sạch 2 tầng → (2) Huấn luyện 3 lớp & Chọn ngưỡng trên Val → (3) Promotion Gate đa tiêu chí (PASS đi tiếp / REJECT chặn hồi quy giữ bản cũ) → (4) Kho Mô hình nguyên tử → (5) Phục vụ API 3 lớp & `POST /reload` → (6) Giám sát & Drift 3 lớp (kèm vòng phản hồi khép kín thả dữ liệu mới vào `data/incoming/`) — hậu thuẫn bởi 2 lớp nền bên dưới (Tái lập/Phiên bản và CI/CD 2 Job).*

### 4.1 Đặc tả 6 bước Pipeline (End-to-End Stage Contract)

| Bước Pipeline | Entry Point / Module | Đầu vào | Tham số kiểm soát (`conf/config.yaml`) | Đầu ra / Artifact | Cổng kiểm chứng (Gate) |
|---|---|---|---|---|---|
| **[1] Nạp & Làm sạch** | `python -m spam_detection.data` · `python -m spam_detection.preprocess` | UCI `.zip`, Mendeley `.csv`, `data/incoming/*` | `data.sources.*`, `preprocess.*`, `val_size=0.15`, `test_size=0.15`, `seed=42` | `data/processed/{train,val,test}.csv`, `reports/cleaning_report.json`, SHA-256 manifest | Xác thực SHA-256; 11 test (`test_data.py` + `test_preprocess.py`); **0% overlap** giữa 3 tập |
| **[2] Huấn luyện & Đánh giá 3 lớp** | `python -m spam_detection.train` (`model.py`, `evaluate.py`, `train.py`) | `train.csv` (6.366), `val.csv` (1.364), `test.csv` (1.365) | `preprocess.*`, `features.*`, `models.*`, `train.auto_select_threshold`, `min_ham_specificity=0.98` | `candidates/<run_id>.{joblib,json}`, `metrics.json`, `evaluation_report.md`, `reference_features.csv` | `TextPreprocessor` + `TF-IDF` bọc trong `sklearn.Pipeline`; 8 test `test_model.py` + 2 test `test_train.py` |
| **[3] Promotion Gate đa tiêu chí** | `promote.py` (tự động cuối `train.py` hoặc CLI) | Candidate `macro_f1` & `ham_specificity` vs `production.json` | `promote.metric=macro_f1`, `min_delta=0.0`, `min_ham_specificity=0.95`, `force=false` | `reports/promotions/<run_id>.json` (`PROMOTED` / `REJECTED`) | Chặn hồi quy `macro_f1` **và** chặn mọi bản tụt `ham_specificity < 0.95` (`test_registry_promote.py`) |
| **[4] Kho Mô hình nguyên tử** | `registry.py` | Candidate đã duyệt | `paths.models_dir`, `paths.model_file` | `models/model.joblib` (461,4 KB), `models/registry/production.json`, `history.jsonl` | Ghi nguyên tử `tempfile` + `os.replace()`; hỗ trợ rollback CLI 1 lệnh |
| **[5] Serving API & Hot-Reload** | `uvicorn spam_detection.api:app` (`api.py`, `Dockerfile`) | `MODEL_PATH`, HTTP JSON (`text` / `texts`) | `MODEL_PATH`, `REQUEST_LOG_PATH`, `DRIFT_REPORT_PATH` | Phản hồi 3 lớp (`label`, `probabilities`, `confidence`, `threat_probability`, `latency_ms`), `POST /reload`, `/metrics`, `logs/requests.jsonl` ẩn danh | `lifespan` fail-fast; Pydantic `422`; 21 test `test_api.py` (gồm test hot-reload & chống lộ raw SMS) |
| **[6] Giám sát & Drift 3 lớp** | `python -m spam_detection.drift`, Prometheus, Grafana | `reference_features.csv` + `logs/requests.jsonl` | `drift.window=500`, `p_value=0.05`, `share_threshold=0.5` | `reports/drift_latest.json`, `GET /drift`, gauge `sms_drift_detected` (0/1), dashboard 5 panel | KS 2 mẫu (5 đặc trưng) + Chi-square 3 lớp; 4 test `test_drift.py`; thả dữ liệu vào `data/incoming/` để chạy lại |

### 4.2 Ma trận Cơ chế An toàn & Xử lý Lỗi dọc theo Pipeline (Failure-Mode & Guard Matrix)

| Bước | Tình huống sự cố (Failure Mode) | Cơ chế bảo vệ đã cài đặt trong mã nguồn | Trạng thái kiểm thử |
|---|---|---|---|
| **[1] Data** | File Mendeley tải bị hỏng/lệch byte | `download_mendeley()` kiểm tra SHA-256 (`68f464b4...`); lệch hash ném `RuntimeError` hoặc tự tải lại | Đã kiểm chứng trên file thật |
| **[1] Preprocess** | Trùng lặp 22–47% hoặc xung đột `uci:spam` vs `mendeley:smishing` | `clean_dataset()` khử trùng theo text chuẩn hóa, ưu tiên nhãn chi tiết 3 lớp cho cặp UCI–Mendeley, loại bỏ xung đột mơ hồ | Đã test (`test_preprocess.py`) |
| **[2] Train** | Bật `wandb.enabled=true` nhưng thiếu `WANDB_API_KEY` | `_init_wandb()` ghi `WARNING` và tiếp tục chạy pipeline bình thường | Đã thiết kế & kiểm tra code |
| **[2] Train** | Đổi cột schema `reports/metrics_history.csv` (2 lớp → 3 lớp) | `_append_history()` tự gộp header cũ + mới (`merged_fields`) và xuất chuẩn LF (`\n`) | Đã test (`test_train.py`) |
| **[3] Promote** | Candidate có `macro_f1` cao nhưng làm tụt `ham_specificity < 0.95` (chặn nhầm nhiều tin thật) | Cổng phụ `min_ham_specificity` lập tức trả `REJECTED` và giữ nguyên production cũ | Đã test (`test_registry_promote.py` & E2E) |
| **[4] Registry** | API đang đọc `model.joblib` đúng lúc ghi đè bản mới | `atomic_copy_artifact()` & `_atomic_write_json()` ghi file tạm cùng thư mục rồi `os.replace()` | Đã test (`test_registry_promote.py`) |
| **[5] Serving** | Khởi động API khi chưa train (`MODEL_PATH` không tồn tại) | `lifespan` dừng ngay (**fail-fast**) với `RuntimeError` hướng dẫn chạy `train` | Đã test (`test_api.py`) |
| **[5] Serving** | Cập nhật mô hình mới mà không muốn restart container | Endpoint `POST /reload` nạp nóng artifact mới ngay lập tức vào `app.state.artifact` | Đã test (`test_api.py` & Docker) |
| **[5] Serving** | Payload rỗng/khoảng trắng, > 5.000 ký tự, batch > 256, hoặc lỗi I/O ổ đĩa khi ghi log | Pydantic chặn `422`; `_log_anonymous_metadata()` bọc `try/except OSError` không làm sập request | Đã test (10 ca `422` trong `test_api.py`) |
| **[6] Drift** | Chưa có log request khi chạy `drift.py` | Trả JSON chuẩn `status: "insufficient_data"`, `drift_detected: false` | Đã test (`test_drift.py`) |

![Sơ đồ kiến trúc tổng thể hệ thống MLOps v0.2.0](figures/06_system_architecture.png)

*Hình 4.2: Sơ đồ triển khai 10 thành phần phần mềm và luồng kết nối hạ tầng cho phiên bản 3 lớp `v0.2.0`.*

### 4.3 Các dịch vụ trong `docker-compose.yml`

| Service | Image / Build | Cổng | Vai trò & Kết nối trong Pipeline |
|---|---|---:|---|
| `api` | Build từ `Dockerfile` (`python:3.11-slim`) | `8000` | FastAPI + uvicorn phục vụ 7 endpoint (gồm `POST /reload`); mount `./models`, `./logs`, `./reports` |
| `prometheus` | `prom/prometheus:v2.55.1` | `9090` | Scrape `http://api:8000/metrics` mỗi 15 giây theo `monitoring/prometheus.yml` |
| `grafana` | `grafana/grafana:11.3.0` | `3000` | Tự động nạp datasource Prometheus và dashboard `monitoring/grafana/dashboards/sms_spam.json` (`admin/admin`) |

### 4.4 Bảng Quyết định Kỹ thuật (Architecture & Pipeline Decision Log)

| # | Hạng mục quyết định | Lựa chọn đã cài đặt (`v0.2.0`) | Lý do & Đánh đổi chấp nhận | Nơi phản ánh trong mã |
|---|---|---|---|---|
| **1** | Bổ sung nguồn dữ liệu | Chọn Mendeley `Dataset_10191.csv` (3 lớp, tải trực tiếp + SHA-256) thay vì NUS SMS (100% `ham`, gây lệch 80:1) | Mở rộng bài toán lên 3 lớp thực tế (`ham/spam/smishing`) và bổ sung +3.628 tin đe dọa duy nhất | `data.py`, `conf/config.yaml` |
| **2** | Khử trùng & xung đột nhãn | Khử 6.438 dòng trùng trước `split`; tinh chỉnh 196 `uci:spam → smishing`; loại 232 xung đột mơ hồ | Đạt **0% overlap** giữa `train`/`val`/`test`, tránh ảo điểm; chấp nhận giảm quy mô từ 15.765 xuống 9.095 dòng sạch | `preprocess.py` |
| **3** | Chống *training–serving skew* | Đóng gói `TextPreprocessor` ngay trong `sklearn.Pipeline` trước `TfidfVectorizer` | Mọi chuẩn hóa `__URL__`/`__PHONE__`/`__MONEY__` tự chạy đồng nhất khi train và khi gọi API | `preprocess.py`, `model.py` |
| **4** | Tách 3 tập `train/val/test` | Stratified `70 / 15 / 15` (`seed=42`); chọn ngưỡng trên `val` (`0.60`) | Giữ tập `test` (1.365 mẫu) hoàn toàn kín, không bị rò rỉ thông tin chọn ngưỡng | `data.py`, `train.py` |
| **5** | Promotion Gate đa tiêu chí | Kiểm tra đồng thời `macro_f1 >= prod + min_delta` và `ham_specificity >= 0.95` | Chặn tuyệt đối mô hình tăng F1 ảo bằng cách chặn nhầm nhiều tin nhắn bình thường | `promote.py`, `conf/config.yaml` |
| **6** | Kiến trúc CPU-only & File Registry | File-based atomic (`os.replace`) + `POST /reload` thay cho MLflow Server/Airflow/K8s | Gọn nhẹ (`461,4 KB` artifact, API p50 `3,56 ms`, 50 test chạy `2,35s`), tránh over-engineering | `registry.py`, `api.py` |
| **7** | Quyền riêng tư Log & Drift | Chỉ lưu 5 đặc trưng số ẩn danh + nhãn dự đoán vào `logs/requests.jsonl` | **0% raw SMS** rò ra ổ đĩa hay tập tham chiếu drift (có test tự động khẳng định) | `drift.py`, `api.py`, `test_api.py` |

### 4.5 Luồng Vận hành Theo Thời gian (End-to-End Sequence)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client / Swagger UI
    participant A as FastAPI (api.py)
    participant L as logs/requests.jsonl (ẩn danh)
    participant D as drift.py (KS + Chi2 3 lớp)
    participant M as Prometheus → Grafana
    participant T as preprocess.py + train.py
    participant P as promote.py + registry.py

    Note over P,A: Khởi động: lifespan nạp models/model.joblib (461 KB, fail-fast nếu thiếu)
    loop Lưu lượng Online / Batch
        C->>A: POST /predict hoặc /predict/batch
        A->>A: Validate (422) → TextPreprocessor → TF-IDF → LogReg → ngưỡng 0,60
        A-->>C: {label: ham|spam|smishing, probabilities, confidence, threat_probability, latency_ms}
        A->>M: Cập nhật 5 Prometheus metrics (/metrics)
        A->>L: Append 5 đặc trưng số ẩn danh + label (0% raw SMS)
    end
    D->>L: Đọc 500 request gần nhất + đối chiếu reference_features.csv
    D->>D: Chạy KS 2 mẫu (5 đặc trưng) + Chi-square 3 lớp
    D->>A: Ghi reports/drift_latest.json (phục vụ GET /drift & gauge sms_drift_detected)
    Note over D,M: Data Drift / Label Shift = Cảnh báo theo dõi (Warning)
    alt Khi thả dữ liệu gán nhãn mới vào data/incoming/
        T->>T: Auto-ingest → Clean (0% overlap) → Train/Val/Test → Chọn ngưỡng trên Val
        T->>P: Gửi candidate (macro_f1 & ham_specificity) qua Promotion Gate
        alt PASS (macro_f1 >= prod & ham_specificity >= 0.95)
            P->>P: Atomic os.replace -> models/model.joblib & production.json
            P->>A: POST /reload (nạp nóng không cần restart container)
        else REJECT
            P->>P: Chặn hồi quy — giữ nguyên bản Production hiện hành
        end
    end
```

---

## 5. Serving & Hot-Reload

### 5.1 REST API 3 lớp với FastAPI (`src/spam_detection/api.py`)
- **`GET /health`:** Trả `{"status": "ok", "model_name": "logreg", "labels": ["ham", "spam", "smishing"]}`.
- **`GET /model`:** Trả `model_name`, `labels`, `threshold` (`0.6`), `run_id`, `data_fingerprint` (SHA-256) và metadata từ `models/registry/production.json`.
- **`POST /reload`:** Nạp nóng `MODEL_PATH` vào `app.state.artifact` mà **không cần khởi động lại container** (trả `503` nếu thiếu file).
- **`POST /predict` (Online):** Validate Pydantic (`1–5.000` ký tự, chặn chuỗi rỗng/khoảng trắng `422`), trả `label`, `confidence`, `threat_probability`, `probabilities` (3 lớp, làm tròn 4 chữ số), `model_name`, `latency_ms`.
- **`POST /predict/batch` (Batch):** Nhận `1–256` tin/request, trả danh sách `predictions`, `model_name`, `latency_ms`.
- **`GET /metrics` & `GET /drift`:** Xuất 5 series Prometheus và trả báo cáo drift mới nhất (`reports/drift_latest.json`).

### 5.2 Chuỗi xử lý 6 bước cho mỗi Request trong Serving Pipeline
1. **Validate biên (Pydantic):** chặn payload sai định dạng với HTTP `422`.
2. **Đo độ trễ (`perf_counter`):** ghi nhận thời gian xử lý thực tế.
3. **Suy luận qua `sklearn.Pipeline`:** thực thi đồng nhất `TextPreprocessor` → `TfidfVectorizer` → `LogisticRegression.predict_proba` (loại trừ *training–serving skew*).
4. **Áp ngưỡng đe dọa (`0.60`):** phân loại `ham` / `spam` / `smishing`, làm tròn 4 chữ số thập phân.
5. **Cập nhật Telemetry Prometheus:** tăng `sms_predictions_total{label, model_name}`, ghi histogram `sms_request_latency_seconds` và `sms_input_chars`.
6. **Ghi log ẩn danh non-blocking:** append 5 đặc trưng số vào `logs/requests.jsonl` trong `try/except OSError` (**0% raw SMS**).

### 5.3 Benchmark hiệu năng Serving 3 lớp & Kích thước mô hình
Đo thực tế trên `FastAPI TestClient` với mô hình 3 lớp thật (`models/model.joblib` = **461,4 KB**, bao gồm cả `TextPreprocessor` + TF-IDF 8.000 chiều):

| Chế độ phục vụ | p50 / request | p95 / request | Thời gian TB / tin | Thông lượng ước tính | Kích thước artifact |
|---|---:|---:|---:|---:|---:|
| Online (`POST /predict`, 1 tin) | **3,56 ms** | **6,68 ms** | 4,125 ms/tin | ~242 tin/s | **461,4 KB** (`model.joblib`) |
| Batch 10 (`POST /predict/batch`) | **5,72 ms** | **11,84 ms** | 0,644 ms/tin | ~1.553 tin/s (~6,4×) | 461,4 KB |
| Batch 50 (`POST /predict/batch`) | **16,58 ms** | **36,83 ms** | **0,377 ms/tin** | **~2.655 tin/s (~11×)** | 461,4 KB |

![Benchmark độ trễ và thông lượng Serving 3 lớp Online vs Batch](figures/07_serving_latency_benchmark.png)

*Hình 5.1: Độ trễ p50/p95 (A) và thông lượng tin/giây (B) khi chạy đầy đủ `TextPreprocessor` + TF-IDF 8.000 chiều + Logistic Regression 3 lớp. Batch 50 đạt thông lượng gấp ~11 lần Online trong khi độ trễ p50 chỉ 16,58 ms.*

- **Về nén mô hình:** Dù tăng lên 3 lớp và 8.000 đặc trưng TF-IDF, artifact `model.joblib` vẫn chỉ **461,4 KB** với độ trễ p50 `3,56 ms` trên CPU nên chưa cần lượng tử hóa/ONNX; khi cần tối ưu thêm có thể bật `joblib.dump(..., compress=3)`.

---

## 6. Chất lượng, Kiểm thử và Giao diện tương tác

### 6.1 Giao diện tương tác (Swagger UI)
FastAPI tự sinh giao diện OpenAPI tại `http://localhost:8000/docs`, hỗ trợ gửi trực tiếp SMS thử nghiệm cho cả 3 lớp (`ham`/`spam`/`smishing`), gọi `/predict/batch`, kích hoạt `POST /reload` và kiểm tra `/health`, `/model`, `/drift`.

### 6.2 Bộ 50 bài kiểm thử tự động (`tests/`)
Toàn bộ **50 test** chạy trong **2,35 giây** (`pytest -v`), trong đó **48/50 test nhanh** chạy hoàn toàn offline trong **1,44 giây** (`pytest -v -m "not slow"`) bằng fixture 3 lớp tổng hợp `small_df` (120 mẫu: `60 ham / 30 spam / 30 smishing`) và `tmp_path` + `monkeypatch`:

| File test | Số lượng | Nội dung kiểm chứng trọng tâm |
|---|---:|---|
| `tests/test_data.py` | 7 | Đọc file thật UCI (5.574) & Mendeley (10.191) (`@pytest.mark.slow`), 3-way `split_train_val_test` rời nhau & tái lập, auto-discovery `data/incoming/*.{csv,jsonl}` |
| `tests/test_preprocess.py` | 4 | Chuẩn hóa thực thể (`__URL__`/`__PHONE__`/`__MONEY__`/`__EMAIL__`/HTML), khử trùng + tinh chỉnh `uci:spam→smishing` + loại xung đột, `joblib` round-trip, E2E `run_preprocess` với file drop-in |
| `tests/test_model.py` | 8 | Fit/predict/proba 3 lớp (`logreg` & `naive_bayes`), đủ 11 trường `evaluate` + 3×3 CM + `log_loss < 1.0`, `select_best_threshold` trên `val`, `compute_learning_curve`, xuất `evaluation_report.md` |
| `tests/test_train.py` | 2 | `_append_history` xuất chuẩn LF, tự migrate schema cột mới & append không rewrite thừa |
| `tests/test_registry_promote.py` | 4 | Logic `decide`, ghi nguyên tử `production.json` + `history.jsonl`, Promotion Gate chặn cả hồi quy `macro_f1` lẫn `ham_specificity < 0.95` & hỗ trợ `force=True` |
| `tests/test_drift.py` | 4 | Trích xuất 5 đặc trưng ẩn danh, KS-test (ổn định vs drift), Chi-square 3 lớp, E2E `run_drift_check` |
| `tests/test_api.py` | 21 | `/health` (3 lớp), `/model` (fingerprint), **`POST /reload`**, `/drift`, `/metrics` (5 series), `/predict` & `/predict/batch` 3 lớp, 10 ca `422`, fail-fast `RuntimeError`, **test bảo mật khẳng định 0% raw SMS trong log** |

---

## 7. Giám sát & Phát hiện Drift 3 lớp

### 7.1 Data Drift (KS 2 mẫu) và Label Shift 3 lớp (Chi-square)
- Khi huấn luyện, `train.py` xuất phân phối tham chiếu ẩn danh của **6.366 mẫu train** vào `reports/reference_features.csv` (chỉ 5 cột số + nhãn 3 lớp `ham`/`spam`/`smishing`, không có cột `text`).
- `src/spam_detection/drift.py` chạy song song 2 kiểm định (`scipy.stats`):
  1. **Feature Drift (`ks_2samp`):** kiểm định trên 5 đặc trưng (`n_chars`, `n_words`, `digit_ratio`, `upper_ratio`, `has_url`), gắn cờ khi `>= 50%` đặc trưng có `p < 0.05`.
  2. **Label Shift 3 lớp (`chisquare`):** đối chiếu tỷ lệ `ham / spam / smishing` dự đoán gần đây với phân phối chuẩn tập train (`53,7% / 20,6% / 25,6%`).

![Phân tích Data Drift KS-test và Label Shift 3 lớp Chi-square](figures/08_drift_detection_analysis.png)

*Hình 7.1: Kiểm chứng thực tế `drift.py` bản 3 lớp — (A) Trên tập Test bình thường, 0/5 đặc trưng drift (`KS <= 0,02`, `drift_detected = False`); trên kịch bản Smishing Surge (250 tin gồm 220 smishing + 30 ham), 5/5 đặc trưng vượt ngưỡng (`KS = 0,25–0,44`, `drift_share = 1,0`). (B) Chi-square 3 lớp không báo động ở lưu lượng thường (`p = 0,999`) và lập tức phát hiện Label Shift khi `smishing` vọt lên 88% (`p < 0,0001`).*

### 7.2 Prometheus, Grafana & Nguyên lý Cảnh báo Drift vs Retrain
- **5 chỉ số Prometheus (`GET /metrics`):** `sms_predictions_total{label, model_name}` (gồm cả 3 nhãn `ham`, `spam`, `smishing`), `sms_request_latency_seconds{endpoint}`, `sms_input_chars`, `sms_model_info{model_name}`, `sms_drift_detected`.
- **Dashboard Grafana (`monitoring/grafana/dashboards/sms_spam.json`):** 5 panel tự động nạp qua `docker compose up -d`, đã cập nhật panel 5 sang **Threat Ratio (Spam + Smishing)** (`label=~"spam|smishing"`).
- **Phân tách vai trò giữa Cảnh báo Drift và Quyết định Retrain:** Data Drift (`sms_drift_detected = 1`) đóng vai trò là **cảnh báo theo dõi sớm (Warning / Cảnh báo vàng)** chứ không tự động ghi đè mô hình production ngay lập tức. Khi cảnh báo xuất hiện, kỹ sư rà soát/bổ sung dữ liệu có nhãn mới vào `data/incoming/` và chạy lại huấn luyện để **Promotion Gate đa tiêu chí** thẩm định trước khi thay thế bản đang phục vụ.
- **Trạng thái Alert hiện tại:** đã có gauge `sms_drift_detected` (0/1) trên Grafana; bước mở rộng tiếp theo là thêm file provisioning cảnh báo 2 mức (`monitoring/grafana/provisioning/alerting/alerts.yml`).

---

## 8. Kiểm soát Vòng đời, Promotion Pipeline và Huấn luyện lại Khép kín

- **8.1 Promotion Gate đa tiêu chí & Atomic Registry (`promote.py` & `registry.py`):**
  - Ứng viên mới chỉ được **PROMOTE** khi thỏa mãn **đồng thời 2 điều kiện**:
    1. `candidate.macro_f1 - production.macro_f1 >= min_delta` (mặc định `0.0`), **VÀ**
    2. `candidate.ham_specificity >= min_ham_specificity` (mặc định `0.95` — chặn mọi bản hy sinh tin bình thường).
  - Khi duyệt, `set_production()` cập nhật nguyên tử (`os.replace`) cả `models/model.joblib` và `models/registry/production.json`, nối lịch sử dòng dõi (`previous_run_id`) vào `history.jsonl` và ghi bằng chứng tại `reports/promotions/<run_id>.json`.
  - **Rollback & Hot-Reload trong 2 lệnh:** `python -m spam_detection.promote --run-id <old_run_id> --force` → `curl -X POST http://localhost:8000/reload`.
- **8.2 Luồng Quyết định Drift → Auto-Ingest → Promotion Gate → Hot-Reload:**

```mermaid
flowchart TD
    D1["drift.py chạy trên 500 request gần nhất"] --> D2{"Feature Drift >= 50%<br/>hoặc Label Shift 3 lớp p < 0.05?"}
    D2 -- "Không" --> OK["Trạng thái bình thường<br/>sms_drift_detected = 0"]
    D2 -- "Có" --> WARN["Cảnh báo theo dõi (Warning)<br/>sms_drift_detected = 1 · GET /drift"]
    WARN --> INC["Thả dữ liệu gán nhãn mới vào data/incoming/*.csv,*.jsonl"]
    INC --> TR["Chạy python -m spam_detection.train<br/>(tự động nạp + làm sạch + chia 70/15/15 + chọn ngưỡng Val)"]
    TR --> GATE{"Promotion Gate đa tiêu chí<br/>macro_f1 >= prod & ham_spec >= 0.95?"}
    GATE -- "PASS (hoặc --force)" --> PROM["Atomic os.replace:<br/>models/model.joblib + production.json"]
    PROM --> REL["POST /reload -> API nạp nóng bản mới"]
    GATE -- "REJECT" --> KEEP["Chặn hồi quy — Giữ bản Production cũ<br/>Lưu bằng chứng promotions/<run_id>.json"]
```

- **8.3 Phạm vi điều phối (không dùng Airflow):** Do tổng thời gian pipeline trên CPU chỉ ~1 phút (đã gồm 4 lượt Learning Curve), không cần triển khai Apache Airflow nặng hạ tầng; khi vận hành liên tục chỉ cần lịch `cron` / GitHub Actions schedule gọi `drift.py` và kích hoạt `train.py` + `POST /reload`.

---

## 9. Pipeline CI/CD và Truyền Artifact

Pipeline kiểm định tự động gồm **3 lớp cổng nối tiếp** (`permissions: contents: read`), đảm bảo **artifact được kiểm thử ở Job 1 chính là artifact được đóng gói và smoke test ở Job 2**:

| Lớp / Job | Tác nhân kích hoạt | Chuỗi bước thực thi tuần tự | Điều kiện qua cổng |
|---|---|---|---|
| **Lớp 0: Local Pre-commit** (`.pre-commit-config.yaml`) | Trước mỗi `git commit` | `trailing-whitespace` → `end-of-file-fixer` → `check-yaml` → `check-added-large-files` → `ruff` → `ruff-format` | 6/6 hook PASS |
| **Lớp 1: CI Job `test`** (`.github/workflows/ci.yaml`) | `push` / `pull_request` vào `main` | Setup Python 3.11 (cache pip) → `pip install` → `ruff check` & `ruff format --check` → `python -m spam_detection.data` → `python -m spam_detection.preprocess` → `pytest -v` (50 tests) → `docker compose config -q` → `python -m spam_detection.train` → đẩy `evaluation_report.md` vào `$GITHUB_STEP_SUMMARY` → upload artifacts `reports/` & `models/` | Toàn bộ 50 test, tiền xử lý, Compose YAML & train 3 lớp thành công |
| **Lớp 2: CI Job `docker`** (`needs: test`) | Chỉ chạy khi Job `test` xanh | Checkout → `download-artifact` (`models/`, **không train lại**) → `docker build -t sms-spam-api .` → chạy container cổng `8000` → smoke test thực tế **7 endpoint** (`/health`, `/model`, **`POST /reload`**, `/metrics` chứa `sms_model_info`, `/drift`, `POST /predict`, `POST /predict/batch`) → dọn container | Xác nhận Docker image nạp đúng artifact 3 lớp và phục vụ trọn vẹn 7 API |

---

## 10. Kết quả Demo và Kiểm chứng Tổng hợp

Toàn bộ kịch bản end-to-end bản **v0.2.0** đã được thực thi và quan sát trực tiếp trên máy local (Windows Python 3.12 `.venv` + Docker Desktop 28.3.0 Linux Python 3.11):

| Kịch bản kiểm chứng | Lệnh thực thi | Kết quả quan sát thực tế | Trạng thái |
|---|---|---|---|
| **1. Lint & Pre-commit** | `ruff check .`, `ruff format --check .`, `pre-commit run --all-files` | 0 lỗi, 18 file đúng chuẩn, 6/6 hook pass | **PASS** |
| **2. Bộ test đầy đủ & Fast Offline** | `pytest -v` · `pytest -v -m "not slow"` | **50 passed** (2,35s) · **48 fast passed** (1,44s) | **PASS** |
| **3. Nạp đa nguồn & Tiền xử lý** | `python -m spam_detection.data` · `python -m spam_detection.preprocess` | Tải UCI (5.574) + Mendeley (10.191, khớp SHA-256) → 9.095 tin duy nhất → `6.366 / 1.364 / 1.365` (**overlap = 0 / 0 / 0**) | **PASS** |
| **4. Train 3 lớp & Chọn ngưỡng Val** | `python -m spam_detection.train` | Tự chọn ngưỡng `val = 0.60`; Test `logreg` **`Macro-F1 = 0.9647`**, **`Ham Spec = 0.9959`**, **`Log Loss = 0.0975`**, **`0` smishing lọt sang ham** → **PROMOTED** | **PASS** |
| **5. Promotion Gate đa tiêu chí** | Baseline (`0.9647 / 0.9959`) vs `macro_f1` thấp (`0.91`) vs `ham_spec` thấp (`0.90`) | Baseline **PROMOTED**; cả ứng viên giảm `macro_f1` lẫn ứng viên tụt `ham_specificity < 0.95` đều bị **REJECTED** | **PASS** |
| **6. Docker Compose & Build Image** | `docker compose config -q` · `docker build -t sms-spam-api .` | Compose hợp lệ (exit 0); build sạch trên `python:3.11-slim` | **PASS** |
| **7. Live Container & 7 Endpoint API** | `/health`, `/model`, `POST /reload`, `/predict` (3 lớp), `/predict/batch`, `/metrics`, `/drift` | `/health` trả 3 lớp, `/reload` OK, `/predict` phân loại chuẩn `ham` (`0.9935`), `spam` (`0.9957`), `smishing` (`0.9993`), `/metrics` đủ 5 series, **0% raw SMS trong log** | **PASS** |
| **8. Drift Detection 3 lớp** | `run_drift_check()` trên Test thường vs Smishing Surge | Test thường: `drift_detected=False` (`0/5` feature, Chi2 `p=0.999`); Surge: `drift_detected=True` (`5/5` feature, Chi2 `p<0.0001`) | **PASS** |

---

## 11. Đối chiếu Yêu cầu và Checklist Môn học

| Nhóm yêu cầu MLOps (IT5414) | Nơi đáp ứng trong repo (`v0.2.0`) | Trạng thái | Ghi chú / Hạng mục mở rộng |
|---|---|---|---|
| **Quản lý mã nguồn (Git)** | 4 nhánh `feat/*`, `CONTRIBUTING.md`, `.gitignore`, `.pre-commit-config.yaml` | Đạt | Bật Branch Protection trên GitHub UI sau khi merge PR |
| **Quản lý dữ liệu & Pipeline (DVC)** | `dvc.yaml` (3 stage `download → preprocess → train`), SHA-256 fingerprint, `data/incoming/` | Đạt 1 phần | Đã có `dvc.yaml` 3 stage + SHA-256; chưa chạy `dvc repro` sinh `dvc.lock` do host chưa cài `dvc` |
| **Tiền xử lý chống rò rỉ & skew** | `preprocess.py` 2 tầng (`clean_dataset` + `TextPreprocessor` trong `sklearn.Pipeline`) | Đạt | 0% overlap giữa `train`/`val`/`test`, đồng nhất 100% giữa train và serving |
| **Tái lập cấu hình & môi trường** | `conf/config.yaml` (Hydra), `requirements.txt` (pinned), `environment.yaml` | Đạt | `conda env create` chưa chạy trên host (chưa cài conda); Python 3.11 đã kiểm chứng qua Docker |
| **Đóng gói Docker & Compose** | `Dockerfile`, `.dockerignore`, `docker-compose.yml` | Đạt | Đã kiểm chứng build & 7 endpoint; chưa mở UI Grafana trực tiếp |
| **Kiểm thử tự động & Lint** | `tests/` (7 file, **50 tests**), `pyproject.toml` (`ruff`, `pytest`) | Đạt | 50/50 passed (`2,35s`), bao phủ tiền xử lý, bảo mật log, hot-reload & Promotion Gate |
| **CI/CD** | `.github/workflows/ci.yaml` (2 job `test` + Job Summary → `docker` 7 API smoke) | Đạt | Chạy tự động trên GitHub Actions khi push/mở PR vào `main` |
| **Triển khai Online, Batch & Reload** | `api.py` (`/predict`, `/predict/batch`, `POST /reload`, `lifespan`) | Đạt | p50 `3,56 ms` (Online), `0,377 ms/tin` (Batch 50), hỗ trợ nạp nóng không downtime |
| **Nén mô hình** | *(Không áp dụng ở v0.2.0)* | Chưa làm | Artifact 3 lớp chỉ **461,4 KB** (~3,6 ms CPU); có thể bật `joblib compress=3` ở bản sau |
| **Giám sát Drift & Logs** | `drift.py` (KS + Chi2 3 lớp), `logs/requests.jsonl` ẩn danh, `/metrics`, `monitoring/` | Đạt | Đủ 5 series Prometheus + dashboard 5 panel Grafana (Threat Ratio) |
| **Cảnh báo (Alert)** | Gauge `sms_drift_detected` (0/1) trên Grafana | Đạt 1 phần | Chưa cấu hình file `monitoring/grafana/provisioning/alerting/alerts.yml` |

---

## 12. Kết luận & Hướng phát triển

- **Kết quả đạt được:** Hệ thống **v0.2.0** hoàn thiện trọn vòng đời **MLOps Level 2 trên CPU** cho bài toán phân loại **3 lớp (`ham / spam / smishing`)**: tự động hợp nhất đa nguồn (UCI + Mendeley + `data/incoming/`) kèm SHA-256 fingerprint, tiền xử lý 2 tầng loại bỏ 100% trùng lặp train/val/test và triệt tiêu *training–serving skew*, chọn ngưỡng độc lập trên `val` (`0.60`), Logistic Regression đạt **`Macro-F1 = 0.9647`** (`Ham Specificity = 0.9959`, `Log Loss = 0.0975`, **`0` tin `smishing` lọt sang `ham`**), Promotion Gate đa tiêu chí + Atomic Registry, 50 bài kiểm thử tự động (`2,35s`), Serving Online/Batch + **`POST /reload`** đóng gói Docker và giám sát Drift 3 lớp bảo vệ tuyệt đối quyền riêng tư.
- **Hạn chế hiện tại:**
  1. Dữ liệu chủ yếu là tiếng Anh và một phần mẫu tăng cường của Mendeley mang dạng thay từ đồng nghĩa (near-duplicate), nên cần tiếp tục thu thập thêm SMS tiếng Việt / tin lừa đảo thực tế qua `data/incoming/`.
  2. Chưa chạy kiểm chứng thực tế `dvc repro` (`dvc.lock`), `conda env create`, giao diện Grafana live và chưa thêm file provisioning luật cảnh báo tự động (`alerts.yml`).
- **Hướng phát triển ưu tiên:**
  1. Thêm file `monitoring/grafana/provisioning/alerting/alerts.yml` (cảnh báo 2 mức Vàng/Đỏ) và script phát lại lưu lượng kèm nhãn phản hồi (`/feedback` + `replay`) để demo live Dashboard Grafana.
  2. Mở rộng dữ liệu SMS tiếng Việt/đa ngữ (thả trực tiếp vào `data/incoming/`), sinh `dvc.lock` và benchmark nén artifact (`joblib compress=3` / `float32`).

---

## Phụ lục

### A. Phân công thành viên

| Họ tên | MSSV | Nhánh chính | Phạm vi phụ trách |
|---|---|---|---|
| **Khổng Lê Cường** | 20260095E | `feat/cuong-env` | Thiết lập repo, môi trường (`environment.yaml`, `requirements.txt`, `pre-commit`, `ruff`), kiến trúc pipeline, tổng hợp báo cáo & `README.md` |
| **Ngô Việt Bắc** | 20260102E | `feat/bac-data-train` | Dữ liệu đa nguồn (`data.py`), tiền xử lý 2 tầng (`preprocess.py`), mô hình (`model.py`), đánh giá 3 lớp (`evaluate.py`), huấn luyện Hydra (`train.py`), Registry/Promotion Gate |
| **Nguyễn Thế Anh** | 20260266E | `feat/anh-api-docker` | Serving FastAPI 3 lớp + `POST /reload` (`api.py`), `Dockerfile`, `docker-compose.yml`, Prometheus/Grafana & kiểm thử container |
| **Hà Ngọc Huy** | 20260084E | `feat/huy-test-ci` | Bộ kiểm thử 50 tests (`tests/`), Drift Detection 3 lớp (`drift.py`), xuất báo cáo tự động & GitHub Actions CI 2 job |

### B. Cách chạy lại toàn bộ dự án (PowerShell / Bash)

```bash
# 1. Tạo môi trường (conda hoặc venv)
conda env create -f environment.yaml && conda activate sms-spam
# Hoặc: python -m venv .venv && pip install -r requirements.txt && pip install -e .

# 2. Tải đa nguồn (UCI + Mendeley + data/incoming/), tiền xử lý 2 tầng và huấn luyện 3 lớp
python -m spam_detection.data
python -m spam_detection.preprocess
python -m spam_detection.train

# 3. Kiểm tra chất lượng mã và chạy toàn bộ 50 test
ruff check . && ruff format --check .
pytest -v

# 4. Chạy trọn bộ API (:8000) + Prometheus (:9090) + Grafana (:3000)
docker compose up -d --build

# 5. Hot-reload sau khi huấn luyện bản mới và kiểm tra Drift 3 lớp
curl -X POST http://localhost:8000/reload
python -m spam_detection.drift
```

### C. Tài liệu tham khảo

- T. A. Almeida, J. M. G. Hidalgo, A. Yamakami, *"Contributions to the Study of SMS Spam Filtering: New Collection and Results"*, ACM DocEng, 2011. UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>
- M. Munoz, M. Islam, *"A Balanced Dataset for Spam and Smishing Detection using Large Language Models (LLMs)"*, Mendeley Data, V1, 2025, DOI: <https://doi.org/10.17632/vmg875v4xs.1> (CC BY 4.0)
- scikit-learn (`Pipeline`, `TfidfVectorizer`, `LogisticRegression`, `MultinomialNB`): <https://scikit-learn.org/stable/>
- Hydra (Configuration Management): <https://hydra.cc/docs/intro/>
- FastAPI & Pydantic: <https://fastapi.tiangolo.com/>
- DVC (Data Version Control): <https://dvc.org/doc>
- SciPy Statistical Functions (`ks_2samp`, `chisquare`): <https://docs.scipy.org/doc/scipy/reference/stats.html>
- Prometheus & Grafana: <https://prometheus.io/docs/> · <https://grafana.com/docs/>
