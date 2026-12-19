# Báo cáo cuối kỳ: Phát hiện tin nhắn SMS Spam — Hệ thống MLOps (IT5414)

- **Repository:** https://github.com/KLCuong863/SMS-Spam-Detection
- **Phiên bản đối chiếu:** nhánh `feat/cuong-env` (MLOps Level 2 trên CPU, 41 test tự động, Docker Compose + Prometheus/Grafana + KS/Chi-square Drift + Model Registry/Promotion Gate + Learning Curve)
- **Ngày hoàn thiện bản thảo (`draft_v2`):** 2026-12-19

## Mục lục

1. [Giới thiệu](#1-giới-thiệu)
2. [Dữ liệu & Data Card](#2-dữ-liệu--data-card)
3. [Mô hình và huấn luyện](#3-mô-hình-và-huấn-luyện)
4. [Kiến trúc Hệ thống & Thiết kế Pipeline MLOps Đầu-Cuối](#4-kiến-trúc-hệ-thống--thiết-kế-pipeline-mlops-đầu-cuối)
5. [Serving](#5-serving)
6. [Chất lượng, Kiểm thử và Giao diện tương tác](#6-chất-lượng-kiểm-thử-và-giao-diện-tương-tác)
7. [Giám sát & Phát hiện Drift](#7-giám-sát--phát-hiện-drift)
8. [Kiểm soát Vòng đời, Promotion Pipeline và Huấn luyện lại Khép kín](#8-kiểm-soát-vòng-đời-promotion-pipeline-và-huấn-luyện-lại-khép-kín)
9. [Pipeline CI/CD và Truyền Artifact](#9-pipeline-cicd-và-truyền-artifact)
10. [Kết quả Demo và Kiểm chứng Tổng hợp](#10-kết-quả-demo-và-kiểm-chứng-tổng-hợp)
11. [Đối chiếu Yêu cầu và Checklist Môn học](#11-đối-chiếu-yêu-cầu-và-checklist-môn-học)
12. [Kết luận & Hướng phát triển](#12-kết-luận--hướng-phát-triển)
13. [Phụ lục & Tài liệu tham khảo](#phụ-lục)

---

## 1. Giới thiệu

- **Bài toán:** Phân loại tự động tin nhắn SMS tiếng Anh thành `ham` (tin nhắn bình thường) hoặc `spam` (quảng cáo/rác/lừa đảo) kèm xác suất `P(spam)` và độ trễ suy luận (`latency_ms`). Hệ thống giải quyết bài toán lọc tin nhắn rác theo thời gian thực (**Online**) và quét tin hàng loạt (**Batch**), ưu tiên hạn chế tối đa việc chặn nhầm tin nhắn quan trọng (False Positive thấp).
- **Mục tiêu môn học (IT5414):** Thiết kế và vận hành trọn vẹn một **Pipeline MLOps đầu-cuối (6 giai đoạn)** lặp lại được và kiểm chứng được — nối liền từ *Data Pipeline → Train & Eval Pipeline → Promotion Gate & Registry → CI/CD Delivery Pipeline → Online/Batch Serving Pipeline → Monitoring & Drift Feedback Loop* — thay vì chỉ tối ưu điểm số mô hình rời rạc.
- **Phạm vi triển khai:** Chạy hoàn toàn trên **CPU** (không yêu cầu GPU), vận hành cục bộ qua môi trường ảo Python 3.11 / `Dockerfile` / `docker-compose.yml` (FastAPI + Prometheus + Grafana) và tự động hóa kiểm thử/build trên GitHub Actions; không triển khai Kubernetes/cloud phức tạp.
- **Tư liệu đối chiếu:** `README.md` (mục A–D), `CONTRIBUTING.md`, `works/nguyentacchung.md`.

---

## 2. Dữ liệu & Data Card

### 2.1 Nguồn và Data Card chuẩn
- Sử dụng bộ **SMS Spam Collection (UCI Machine Learning Repository)**, tải và giải nén tự động bằng `python -m spam_detection.data` từ `https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip` thành file `data/raw/SMSSpamCollection` (định dạng TSV 2 cột `label` và `text`, không header; thư mục `data/` bị loại trừ trong `.gitignore`).

| Thuộc tính Data Card | Giá trị thực tế kiểm chứng |
|---|---|
| **Tên & Nguồn** | UCI SMS Spam Collection (Almeida, Hidalgo & Yamakami, 2011; ID 228) |
| **Ngôn ngữ & Thời điểm** | Tiếng Anh (chủ yếu Vương quốc Anh/Singapore, ~2012) |
| **Quy mô & Tỷ lệ lớp** | **5.574 tin nhắn** — `4.827 ham` (86,60%) / `747 spam` (13,40%), tỷ lệ mất cân bằng **~6,5 : 1** |
| **Schema & Độ sạch** | 2 cột (`label ∈ {"ham","spam"}`, `text: str`), **0 giá trị null/rỗng**, **0 xung đột nhãn** |
| **Độ trùng lặp & Từ vựng** | **403 dòng trùng nguyên văn (7,23%)** → 5.171 tin duy nhất; 7.756 từ tập train, tỷ lệ OOV trên test **5,88%** |
| **Nhiễu định dạng** | 309 dòng (5,5%) chứa HTML entities (`&lt;#&gt;`, `&amp;`); 483 dòng (8,7%) chứa non-ASCII (chủ yếu `£`) |
| **Quyền riêng tư (PII)** | Dữ liệu công khai học thuật; trong vận hành thực tế **tuyệt đối không lưu nội dung SMS gốc** vào log hay tập tham chiếu drift |
| **Thước đo đánh giá phù hợp** | Ưu tiên **Precision, Recall, F1 lớp `spam`** và **PR-AUC** (cùng Specificity/FPR để tránh chặn nhầm tin thật); Accuracy chỉ báo cáo tham khảo |

![Phân tích khám phá dữ liệu EDA – phân bố lớp, độ dài ký tự và phân tách đặc trưng](figures/01_class_and_feature_distribution.png)

*Hình 2.1: Phân bố lớp (A), phân bố độ dài ký tự (B) và mức phân tách 4 đặc trưng giữa `ham` và `spam` (C). Tin `spam` dài gần gấp đôi `ham` (trung vị 149 vs 52 ký tự), tỷ lệ chữ số cao gấp ~28 lần (11,65% vs 0,42%), tỷ lệ chứa URL cao gấp >350 lần (14,19% vs 0,04%), và chứa từ khóa/tiền tệ quảng cáo ở 61,71% mẫu (so với 3,09% ở `ham`).*

### 2.2 Kiểm toán chất lượng, làm sạch và chống rò rỉ dữ liệu
- **Độ sạch cơ bản:** **0 dòng rỗng/null**, **0 xung đột nhãn** (không có tin nào vừa gán `ham` vừa gán `spam`). Từ vựng tập train có **7.756 từ**, tỷ lệ từ ngoài từ vựng (OOV) trên tập test là **5,88%**.
- **Nhiễu định dạng ghi nhận:** 309 dòng (5,5%) chứa HTML entities (`&lt;#&gt;`, `&amp;`, `&gt;`), 483 dòng (8,7%) chứa ký tự non-ASCII (chủ yếu `£`).
- **Phát hiện trùng lặp & rò rỉ ngầm qua duplicate:** Bộ dữ liệu có **403 dòng trùng nguyên văn (7,23%)** (`309 ham`, `94 spam`; chỉ còn **5.171 tin duy nhất**). Trên split 80/20 (`seed=42`), có **135/1.115 mẫu test (12,11%)** xuất hiện nguyên văn trong tập train — riêng lớp `spam` là **33/149 mẫu (22,15%)**. Nhóm giữ nguyên đủ 5.574 dòng theo đúng mốc chuẩn UCI của đề bài nhưng ghi nhận rõ hiện tượng này để đánh giá trung thực hiệu năng trên *unseen spam*.
- **Chống data leakage ở bước trích xuất đặc trưng:** `TfidfVectorizer` được đóng gói bên trong `sklearn.pipeline.Pipeline` (`src/spam_detection/model.py`), đảm bảo từ điển và trọng số IDF **chỉ `fit` trên tập train**.

### 2.3 Chiến lược chia tập Train / Test
- Chia **stratified 80/20** bằng `split(df, test_size=0.2, seed=42)` (`src/spam_detection/data.py`):
  - **Train (80%):** **4.459 mẫu** (`3.861 ham` / `598 spam`, tỷ lệ spam 13,41%; gồm `3.658 ham` và `539 spam` duy nhất).
  - **Test (20%):** **1.115 mẫu** (`966 ham` / `149 spam`, tỷ lệ spam 13,36%).

![Chia dữ liệu stratified 80/20 và kiểm toán trùng lặp Train–Test](figures/02_data_split_and_duplicates.png)

*Hình 2.2: (A) Phân bố `ham`/`spam` bảo toàn tỷ lệ ~13,4% qua stratified split 80/20; (B) Tỷ lệ tin duy nhất so với trùng lặp/overlap giữa tập train và test.*

### 2.4 Pipeline Dữ liệu & Đồ thị phụ thuộc (`dvc.yaml`)
- Pipeline dữ liệu và huấn luyện được mô tả tường minh dưới dạng DAG 2 stage trong `dvc.yaml` (kèm `.dvcignore`), liên kết chặt giữa mã nguồn (`deps`), tham số (`params`), dữ liệu/artifact (`outs`) và chỉ số (`metrics`):

| Stage (`dvc.yaml`) | Lệnh thực thi (`cmd`) | Phụ thuộc (`deps` & `params`) | Đầu ra (`outs` / `metrics`) |
|---|---|---|---|
| **`download`** | `python -m spam_detection.data` | `src/spam_detection/data.py`; `conf/config.yaml:data` | `outs`: `data/raw/SMSSpamCollection` |
| **`train`** | `python -m spam_detection.train` | `data/raw/SMSSpamCollection` + 7 module `src/spam_detection/*.py`; `conf/config.yaml:{seed, test_size, threshold, features, models, train, promote}` | `outs`: `models/model.joblib`; `metrics`: `reports/metrics.json` (`cache: false`) |

- Nhờ khai báo dependency graph này, bất kỳ thay đổi nào ở code tiền xử lý, siêu tham số TF-IDF/mô hình hoặc ngưỡng `promote` đều làm vô hiệu đúng stage liên quan để chạy lại có kiểm soát. *(Ghi chú trung thực: đã có `dvc.yaml` sẵn sàng cấu trúc; chưa chạy `dvc init`/`dvc repro` sinh `dvc.lock` do máy phát triển chưa cài `dvc`.)*

### 2.5 Kiểm tra dữ liệu tự động
- `tests/test_data.py` kiểm tra tự động 4 tiêu chí: đủ 5.574 dòng trên file UCI thật (`@pytest.mark.slow`, tự skip nếu chưa tải), nhãn chỉ thuộc `{"ham", "spam"}`, tổng số dòng và tỷ lệ spam sau `split` lệch dưới `0.05`, và tính tái lập 100% khi chạy lại cùng `seed=42`.

---

## 3. Mô hình và huấn luyện

### 3.1 Hai mô hình và siêu tham số (`conf/config.yaml`)
Nhóm xây dựng 2 mô hình tuyến tính nhẹ trên CPU dùng chung bộ trích xuất đặc trưng **TF-IDF** (`max_features=5000`, `ngram_range=[1, 2]`, `lowercase=true`, `sublinear_tf=true`):
- **Baseline & Champion (`logreg`):** `LogisticRegression(C=10.0, max_iter=1000, random_state=42)`.
- **Mô hình so sánh (`naive_bayes`):** `MultinomialNB(alpha=0.1)`.
- Ngưỡng quyết định mặc định: `threshold = 0.5`.

### 3.2 Kết quả so sánh 2 mô hình (tập test 1.115 mẫu, `seed = 42`)

| Mô hình | Precision (spam) | Recall (spam) | **F1 (spam)** | Specificity (ham) | ROC-AUC | **PR-AUC** | Log Loss | Accuracy (tham khảo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TF-IDF + Logistic Regression** | **0.9926** | **0.8993** | **0.9437** | **0.9990** | **0.9922** | **0.9797** | **0.0530** | **0.9857** |
| TF-IDF + Multinomial NB | 0.9779 | 0.8926 | 0.9333 | 0.9969 | 0.9886 | 0.9712 | 0.0577 | 0.9830 |

![So sánh hiệu năng 2 mô hình và Confusion Matrix](figures/03_model_comparison_and_cm.png)

*Hình 3.1: Logistic Regression dẫn đầu Multinomial Naive Bayes trên mọi chỉ số đánh giá (Log Loss thấp hơn 0,0530 vs 0,0577 cho thấy xác suất được hiệu chỉnh tốt hơn) và chỉ gây ra đúng **1 False Positive** trên 966 tin `ham` (Specificity = 99,90%).*

### 3.3 Đường cong ROC, Precision–Recall và Quét ngưỡng (`threshold_sweep`)
- `evaluate.py` tự động tính `threshold_sweep` trực tiếp từ `y_proba` (không cần train lại) tại 4 mốc `0.30 / 0.40 / 0.50 / 0.60` và ghi vào `reports/evaluation_report.md`:

| Ngưỡng `P(spam)` | Precision (spam) | Recall (spam) | **F1 (spam)** | FP (`ham→spam`) | FN (`spam→ham`) |
|---:|---:|---:|---:|---:|---:|
| **0.30** | 0.9720 | **0.9329** | **0.9521** | 4 | **10** |
| **0.40** | 0.9786 | 0.9195 | 0.9481 | 3 | 12 |
| **0.50** *(mặc định)* | 0.9926 | 0.8993 | 0.9437 | 1 | 15 |
| **0.60** | **1.0000** | 0.8859 | 0.9395 | **0** | 17 |

![Đường cong ROC và Precision–Recall kèm các mốc ngưỡng quyết định](figures/04_roc_pr_curves_and_threshold.png)

*Hình 3.2: Đường cong ROC (A) và Precision–Recall kèm 4 điểm ngưỡng hoạt động của Logistic Regression (B). Hạ ngưỡng xuống `0.30` tăng F1 lên `0.9521` (giảm sót spam từ 15 → 10), trong khi nâng lên `0.60` đạt Precision tuyệt đối `1.0000` (FP = 0).*

### 3.4 Đường cong học (Learning Curve) — Đánh giá độ đủ dữ liệu
- `compute_learning_curve()` (tích hợp tự động trong `train.py`) đánh giá `logreg` ở các mốc `25% / 50% / 75% / 100%` tập train:

| Tỷ lệ tập train | Số mẫu train | Số mẫu `spam` | Precision | Recall | **F1 (spam)** | **PR-AUC** |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 1.114 | 149 | 1.0000 | 0.8322 | 0.9084 | 0.9695 |
| 50% | 2.229 | 299 | 1.0000 | 0.8993 | 0.9470 | 0.9785 |
| 75% | 3.344 | 448 | 0.9926 | 0.8993 | 0.9437 | 0.9786 |
| **100%** | **4.459** | **598** | **0.9926** | **0.8993** | **0.9437** | **0.9797** |

![Đường cong học Learning Curve của TF-IDF + Logistic Regression](figures/05_learning_curve.png)

*Hình 3.3: Đường cong học chứng minh hiệu năng tiệm cận bão hòa từ mốc 50%–75% dữ liệu train (`PR-AUC` chỉ tăng `+0.0012` từ 2.229 lên 4.459 mẫu). Cỡ mẫu hiện tại đủ cho mô hình tuyến tính TF-IDF, nhưng 539 spam duy nhất vẫn nhỏ nếu mở rộng sang production đa ngữ.*

### 3.5 Luồng thực thi 9 bước của Pipeline Huấn luyện (`train.py` & Hydra)
Mỗi lần chạy `python -m spam_detection.train` (hoặc kèm Hydra CLI override như `models.logreg.C=1.0 features.max_features=3000`), hàm `run(cfg)` thực thi chuỗi 9 bước khép kín và có thể tái lập 100%:
1. **Nạp cấu hình & ghi nhận phiên chạy (Hydra):** `@hydra.main(config_path="../../conf", config_name="config")` phân giải tham số và lưu bản sao cấu hình thực tế vào `outputs/<YYYY-MM-DD>/<HH-MM-SS>/`.
2. **Nạp & chia tập dữ liệu:** Gọi `download()` → `load_data()` (5.574 dòng) → `split(test_size=0.2, seed=42)` thu về `train_df` (4.459) và `test_df` (1.115).
3. **Tạo mốc tham chiếu Drift ẩn danh:** Gọi `save_reference_features(train_df, "reports/reference_features.csv")` trích xuất 5 cột đặc trưng số (`n_chars`, `n_words`, `digit_ratio`, `upper_ratio`, `has_url`) + `label`, **không lưu raw SMS**.
4. **Huấn luyện tuần tự các mô hình qua `sklearn.Pipeline`:** Với từng `name ∈ {logreg, naive_bayes}`, `build_pipeline(name, cfg)` đóng gói `TfidfVectorizer` và bộ phân loại thành một `Pipeline` duy nhất (`fit` chỉ trên `train_df`, loại trừ data leakage).
5. **Đánh giá 8 metric & ghi lịch sử:** Tính `precision`, `recall`, `f1`, `specificity`, `roc_auc`, `pr_auc`, `log_loss`, `accuracy`, `confusion_matrix`; lưu `reports/confusion_matrix_<model>.csv`; nối dòng vào `reports/metrics_history.csv` (chuẩn LF, tự động migrate cột mới không ghi đè mất lịch sử) và log lên Weights & Biases nếu `wandb.enabled=true` + có `WANDB_API_KEY` (thiếu key thì cảnh báo và tiếp tục an toàn).
6. **Phân tích nhạy ngưỡng & Đường cong học:** Chạy `threshold_sweep` (`0.3/0.4/0.5/0.6`) và `compute_learning_curve` (`25%/50%/75%/100%`) cho `serve_model`.
7. **Đóng gói ứng viên (Candidate Artifact):** Lưu `models/candidates/<run_id>.joblib` (chứa `pipeline`, `model_name`, `threshold`, `run_id`) và metadata `models/candidates/<run_id>.json`.
8. **Đi qua Cổng kiểm duyệt (Promotion Gate):** Gọi `evaluate_and_promote()` so sánh `f1_spam` với `models/registry/production.json`; chỉ ghi đè nguyên tử (`os.replace`) `models/model.joblib` khi `delta >= min_delta` (hoặc `promote.force=true`), đồng thời lưu quyết định vào `reports/promotions/<run_id>.json`.
9. **Xuất báo cáo tổng hợp:** Ghi `reports/metrics.json` (đủ config, metrics, threshold sweep, learning curve, promotion decision) và sinh tự động `reports/evaluation_report.md` để đẩy thẳng lên GitHub Actions Job Summary.

---

## 4. Kiến trúc Hệ thống & Thiết kế Pipeline MLOps Đầu-Cuối

Trọng tâm kỹ thuật của dự án là **Pipeline MLOps khép kín gồm 6 giai đoạn**, trong đó mọi chuyển giao giữa các giai đoạn đều đi qua **artifact định danh rõ ràng**, được kiểm soát bởi lớp cấu hình tập trung (Control Plane: Git, Pre-commit, Hydra, `dvc.yaml`, pinned `requirements.txt`) và bảo vệ bởi các cổng kiểm chứng tự động.

![Vòng đời Pipeline MLOps đầu-cuối 6 giai đoạn](figures/09_mlops_pipeline_lifecycle.png)

*Hình 4.1: Luồng Pipeline MLOps đầu-cuối đọc trực tiếp từ trái sang phải qua 6 bước vận hành chính — (1) Dữ liệu → (2) Huấn luyện & Đánh giá → (3) Promotion Gate (PASS đi tiếp / REJECT chặn hồi quy giữ bản cũ) → (4) Kho Mô hình → (5) Phục vụ API → (6) Giám sát & Drift (kèm vòng phản hồi khép kín khi phát hiện Drift) — được hậu thuẫn bởi 2 lớp nền bên dưới (Tái lập/Phiên bản và Pipeline CI/CD).*

### 4.1 Đặc tả 6 giai đoạn Pipeline (End-to-End Stage Contract)

| Giai đoạn | Entry Point / Module | Đầu vào | Tham số kiểm soát | Đầu ra / Artifact | Cổng kiểm chứng (Gate) |
|---|---|---|---|---|---|
| **[1] Data Pipeline** | `python -m spam_detection.data` (`data.py`) | UCI `.zip` | `data.*`, `test_size=0.2`, `seed=42` | `data/raw/SMSSpamCollection`, `train_df` (4.459), `test_df` (1.115) | 4 test trong `test_data.py` (schema nhãn, stratified < 0,05, tái lập seed) |
| **[2] Train & Eval Pipeline** | `python -m spam_detection.train` (`model.py`, `train.py`, `evaluate.py`) | `train_df`, `test_df` | `features.*`, `models.*`, `threshold`, `threshold_sweep`, `learning_curve_fractions` | `models/candidates/<run_id>.{joblib,json}`, `reports/metrics.json`, `evaluation_report.md`, `metrics_history.csv`, `reference_features.csv` | `sklearn.Pipeline` chống leakage; 8 test trong `test_model.py` + 2 test `test_train.py` |
| **[3] Promotion Gate & Registry** | `promote.py`, `registry.py` | Candidate `f1_spam` vs `production.json` | `promote.metric=f1_spam`, `promote.min_delta=0.0`, `promote.force=false` | `models/model.joblib`, `models/registry/production.json`, `history.jsonl`, `reports/promotions/<run_id>.json` | Chặn tuyệt đối ứng viên hồi quy (`delta < min_delta` → REJECT); ghi nguyên tử `os.replace` (`test_registry_promote.py`) |
| **[4] CI/CD Delivery Pipeline** | `.pre-commit-config.yaml`, `.github/workflows/ci.yaml`, `Dockerfile` | Git push / PR vào `main` | Python `3.11`, pinned `requirements.txt`, `permissions: contents: read` | CI Job Summary, artifacts `reports` & `model`, image `sms-spam-api` | 6 hook pre-commit → Job 1 `test` (ruff + 41 tests + compose + train) → Job 2 `docker` build & smoke test 6 endpoint |
| **[5] Serving Pipeline** | `uvicorn spam_detection.api:app` (`api.py`) | `MODEL_PATH`, HTTP JSON (`text` / `texts`) | `MODEL_PATH`, `LOG_PATH`, `DRIFT_REPORT_PATH` | JSON response (`label`, `spam_probability`, `model_name`, `latency_ms`), `/metrics` (5 series), `logs/requests.jsonl` ẩn danh | `lifespan` fail-fast (`RuntimeError`), Pydantic `422`, 19 test trong `test_api.py` (gồm test chống lộ raw SMS) |
| **[6] Monitoring & Drift Loop** | `python -m spam_detection.drift` (`drift.py`), Prometheus, Grafana | `reference_features.csv` + `logs/requests.jsonl` | `drift.window=500`, `drift.p_value=0.05`, `drift.share_threshold=0.5` | `reports/drift_latest.json`, `GET /drift`, gauge `sms_drift_detected` (0/1), dashboard 5 panel | KS 2 mẫu (5 đặc trưng) + Chi-square label shift; 4 test `test_drift.py`; `drift_detected=True` kích retrain Stage [1]..[3] |

### 4.2 Ma trận Cơ chế An toàn & Xử lý Lỗi dọc theo Pipeline (Failure-Mode & Guard Matrix)

Một pipeline MLOps đáng tin cậy không chỉ chạy đúng khi dữ liệu đẹp mà phải xử lý an toàn mọi tình huống lỗi ở từng mắt xích:

| Giai đoạn | Tình huống sự cố (Failure Mode) | Cơ chế bảo vệ đã cài đặt trong mã nguồn | Trạng thái kiểm thử |
|---|---|---|---|
| **[1] Data** | Chưa có file `SMSSpamCollection` cục bộ | `download()` tự tải & giải nén từ UCI; `test_data.py` đánh dấu `@pytest.mark.slow` tự skip khi offline | Đã test (`test_data.py`) |
| **[2] Train** | Truyền sai tên mô hình hoặc `serve_model` không tồn tại | `build_pipeline()` / `run()` ném `ValueError` liệt kê rõ danh sách hợp lệ (`logreg`, `naive_bayes`) | Đã test (`test_model.py`) |
| **[2] Train** | Bật `wandb.enabled=true` nhưng thiếu `WANDB_API_KEY` hoặc chưa cài `wandb` | `_init_wandb()` ghi `WARNING` và tiếp tục chạy pipeline bình thường, không làm hỏng huấn luyện | Đã thiết kế & kiểm tra code |
| **[2] Train** | Thay đổi schema cột của `reports/metrics_history.csv` giữa các phiên bản | `_append_history()` đọc header cũ, tự động gộp cột mới (`merged_fields`) và ghi chuẩn LF (`\n`), không rewrite thừa khi cột khớp | Đã test (`test_train.py`) |
| **[3] Promote** | Mô hình mới suy giảm chất lượng (vd. `C=1.0` làm F1 giảm `-0.0433`) | `decide()` trả `REJECTED`, giữ nguyên `models/model.joblib` và `production.json` hiện hành; lưu bằng chứng tại `reports/promotions/` | Đã test thực tế & `test_registry_promote.py` |
| **[3] Registry** | API đang đọc `model.joblib` đúng lúc hệ thống ghi đè mô hình mới | `atomic_copy_artifact()` và `_atomic_write_json()` ghi ra file tạm trong cùng thư mục rồi đổi tên nguyên tử bằng `os.replace()` | Đã test (`test_registry_promote.py`) |
| **[5] Serving** | Khởi động API khi chưa train (`MODEL_PATH` không tồn tại) | `lifespan` dừng ngay lúc khởi động (**fail-fast**) với `RuntimeError` hướng dẫn chạy `python -m spam_detection.train` | Đã test (`test_api.py`) |
| **[5] Serving** | Request gửi chuỗi rỗng/khoảng trắng, vượt 5.000 ký tự, hoặc batch > 256 tin | Pydantic validation chặn ngay ở lớp biên với HTTP `422 Unprocessable Entity` | Đã test (10 ca trong `test_api.py`) |
| **[5] Serving** | Lỗi ổ đĩa/quyền ghi khi append `logs/requests.jsonl` | Khối `try/except` trong `_log_prediction()` ghi cảnh báo và **không làm gián đoạn phản hồi dự đoán** cho người dùng | Đã cài đặt (`api.py`) |
| **[6] Drift** | Chưa có log request thực tế khi chạy `drift.py` | `run_drift_check()` trả JSON chuẩn `status: "insufficient_data"`, `drift_detected: false` (không crash chia cho 0) | Đã test (`test_drift.py`) |

![Sơ đồ kiến trúc tổng thể hệ thống MLOps – SMS Spam Detection](figures/06_system_architecture.png)

*Hình 4.2: Sơ đồ triển khai 10 thành phần phần mềm và luồng kết nối hạ tầng (Offline Training & Registry, Docker Compose Serving + Monitoring, và CI/CD).*

### 4.3 Các dịch vụ trong `docker-compose.yml`

| Service | Image / Build | Cổng | Vai trò & Kết nối trong Pipeline |
|---|---|---:|---|
| `api` | Build từ `Dockerfile` (`python:3.11-slim`) | `8000` | FastAPI + uvicorn phục vụ 6 endpoint; mount `./models`, `./logs`, `./reports` để chia sẻ artifact & log giữa các giai đoạn |
| `prometheus` | `prom/prometheus:v2.55.1` | `9090` | Scrape `http://api:8000/metrics` mỗi 15 giây theo `monitoring/prometheus.yml` |
| `grafana` | `grafana/grafana:11.3.0` | `3000` | Tự động nạp datasource Prometheus và dashboard `monitoring/grafana/dashboards/sms_spam.json` (`admin/admin`) |

### 4.4 Hợp đồng giao diện giữa các module (`works/nguyentacchung.md`)
Để 4 thành viên phát triển song song trên 4 nhánh mà không gãy đường ống pipeline, nhóm khóa cố định hợp đồng đầu vào/đầu ra ngay từ đầu:
- `data.py`: `download(raw_dir)` → path; `load_data(path)` → DataFrame `(label, text)`; `split(df, test_size, seed)` → `(train_df, test_df)`.
- `model.py`: `build_pipeline(name, cfg)` (`name ∈ {"logreg", "naive_bayes"}`) → `sklearn.Pipeline`.
- `evaluate.py`: `evaluate(y_true, y_pred, y_proba=None)` → dict 9 trường; `threshold_sweep(...)`; `compute_learning_curve(...)`; `save_evaluation_report(...)`.
- `registry.py` / `promote.py`: `get_production`, `set_production` (atomic `os.replace`), `evaluate_and_promote`.
- `drift.py`: `extract_text_features`, `detect_feature_drift` (KS 2 mẫu), `detect_label_shift` (Chi-square), `run_drift_check`.
- `api.py`: `GET /health`, `GET /model`, `GET /metrics`, `GET /drift`, `POST /predict`, `POST /predict/batch`.

### 4.5 Bảng Quyết định Kỹ thuật (Architecture & Pipeline Decision Log)

Mọi lựa chọn thiết kế trong hệ thống đều có căn cứ kỹ thuật rõ ràng và gắn trực tiếp với mã nguồn/tham số thực tế:

| # | Hạng mục quyết định | Lựa chọn đã cài đặt | Lý do & Đánh đổi chấp nhận | Nơi phản ánh trong mã |
|---|---|---|---|---|
| **1** | Dòng trùng lặp (7,23%) | Giữ nguyên 5.574 dòng theo mốc chuẩn UCI; ghi nhận rõ overlap 22,15% ở test spam | Đảm bảo đối chiếu công bằng với chuẩn đề bài; đồng thời minh bạch rủi ro lạc quan nhẹ khi báo cáo | `data.py`, Mục 2.2 |
| **2** | Chống data leakage & train–serve skew | Bọc `TfidfVectorizer` bên trong `sklearn.Pipeline` | Từ vựng/IDF chỉ `fit` trên tập train và được đóng gói nguyên khối vào `model.joblib` cho API | `model.py`, `api.py` |
| **3** | Chiến lược chia dữ liệu | Stratified 80/20 cố định `seed=42` | Bảo toàn tỷ lệ spam ~13,4% và tái lập 100%; hạn chế đã nhận diện: chưa tách riêng tập `val` để tune ngưỡng độc lập | `data.py`, `conf/config.yaml` |
| **4** | Ngưỡng quyết định (`threshold`) | Mặc định `0.5` + tự động xuất `threshold_sweep` (`0.3–0.6`) | `0.5` giữ FP cực thấp (1/966 ham); bảng sweep cung cấp sẵn phương án vận hành (`0.3` cho F1 `0.9521`, `0.6` cho `FP=0`) | `evaluate.py`, `train.py` |
| **5** | Registry & Promotion Gate | File-based atomic (`tempfile` + `os.replace`) thay cho MLflow Server + DB | Loại bỏ hạ tầng nặng không cần thiết với model 202,8 KB nhưng vẫn đảm bảo an toàn đọc/ghi đồng thời và rollback | `registry.py`, `promote.py` |
| **6** | Kiến trúc CPU-only (không GPU/Airflow/K8s) | TF-IDF + LogReg/NB chạy thuần CPU + Docker Compose | Train < 2s, 41 test chạy 1,49s, API p50 1,53 ms; tránh over-engineering trong phạm vi học phần | `Dockerfile`, `docker-compose.yml` |
| **7** | Quyền riêng tư Log & Drift | Chỉ lưu 5 đặc trưng số ẩn danh (`n_chars`, `n_words`, `digit_ratio`, `upper_ratio`, `has_url`) | Không bao giờ ghi raw SMS ra `logs/requests.jsonl` hay `reference_features.csv` (có test kiểm chứng) | `drift.py`, `api.py`, `test_api.py` |

### 4.6 Luồng Vận hành Theo Thời gian (End-to-End Sequence)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client / Swagger UI
    participant A as FastAPI (api.py)
    participant L as logs/requests.jsonl (ẩn danh)
    participant D as drift.py (KS + Chi2)
    participant M as Prometheus → Grafana
    participant T as train.py (Hydra)
    participant P as promote.py + registry.py

    Note over P,A: Khởi động: lifespan nạp models/model.joblib (fail-fast nếu thiếu)
    loop Lưu lượng Online / Batch
        C->>A: POST /predict hoặc /predict/batch
        A->>A: Validate Pydantic (422) → Pipeline.predict_proba → threshold
        A-->>C: {label, spam_probability, model_name, latency_ms}
        A->>M: Cập nhật 5 Prometheus metrics (/metrics)
        A->>L: Append 5 đặc trưng số ẩn danh + label (0% raw SMS)
    end
    D->>L: Đọc cửa sổ 500 request gần nhất + đối chiếu reference_features.csv
    D->>D: Chạy KS 2 mẫu (5 đặc trưng) + Chi-square (label shift)
    D->>A: Ghi reports/drift_latest.json (phục vụ GET /drift & gauge sms_drift_detected)
    Note over D,M: Data Drift / Label Shift = Cảnh báo theo dõi (Warning)
    alt Khi có dữ liệu gán nhãn mới / xác nhận cần cập nhật
        T->>T: Train logreg & naive_bayes + 8 metrics + Sweep + Learning Curve
        T->>P: Gửi candidate f1_spam qua Promotion Gate
        alt delta >= min_delta (PASS)
            P->>P: Atomic os.replace -> models/model.joblib & production.json
            Note over P,A: Khởi động lại container API (hoặc mở rộng POST /reload) để nạp bản mới
        else delta < min_delta (REJECT)
            P->>P: Chặn hồi quy — giữ nguyên bản Production hiện hành
        end
    end
```

---

## 5. Serving

### 5.1 REST API với FastAPI (`src/spam_detection/api.py`)
- **`GET /health`:** Trả `{"status": "ok", "model_name": "logreg"}`.
- **`GET /model`:** Trả `model_name`, `threshold`, `run_id` và metadata đầy đủ từ `models/registry/production.json`.
- **`POST /predict` (Online):** Nhận `{"text": str}` (validate Pydantic: 1–5.000 ký tự, từ chối chuỗi rỗng hoặc toàn khoảng trắng với mã `422`), trả `{"label", "spam_probability" (làm tròn 4 chữ số), "model_name", "latency_ms"}`.
- **`POST /predict/batch` (Batch):** Nhận `{"texts": list[str]}` (1–256 tin/request, validate từng phần tử → `422`), trả `{"predictions": [...], "model_name", "latency_ms"}`.
- **`GET /metrics` & `GET /drift`:** Xuất chỉ số Prometheus và đọc báo cáo drift mới nhất (`reports/drift_latest.json`).

### 5.2 Quản lý vòng đời nạp mô hình (`lifespan`) & Đường đi Request trong Serving Pipeline
- **Khởi tạo 1 lần (`lifespan`):** `@asynccontextmanager async def lifespan(app)` nạp `MODEL_PATH` (mặc định `models/model.joblib`) một lần duy nhất vào `app.state.artifact` và ghi nhãn `sms_model_info{model_name}` lên Prometheus. Nếu thiếu file artifact, ứng dụng **fail-fast** bằng `RuntimeError` hướng dẫn chạy `python -m spam_detection.train`.
- **Chuỗi xử lý 6 bước cho mỗi yêu cầu suy luận (`/predict` hoặc `/predict/batch`):**
  1. **Validate đầu vào (Pydantic):** Kiểm tra độ dài 1–5.000 ký tự, từ chối chuỗi rỗng/toàn khoảng trắng và batch ngoài `[1, 256]` (HTTP `422`).
  2. **Đo thời gian suy luận (`perf_counter`):** Bắt đầu đồng hồ đo chính xác độ trễ end-to-end.
  3. **Suy luận qua `sklearn.Pipeline`:** Chạy đồng nhất `TfidfVectorizer.transform` + `clf.predict_proba` trên đúng bộ từ vựng đã đóng gói trong artifact (loại trừ *training-serving skew*).
  4. **Áp ngưỡng & định dạng:** So sánh `P(spam) >= threshold`, gán nhãn `spam`/`ham`, làm tròn `spam_probability` đến 4 chữ số thập phân, tính `latency_ms`.
  5. **Cập nhật Telemetry Prometheus:** Tăng bộ đếm `sms_predictions_total{label, model_name}`, ghi histogram `sms_request_latency_seconds{endpoint}` và `sms_input_chars`.
  6. **Ghi log ẩn danh non-blocking:** Trích xuất 5 đặc trưng số qua `extract_single_text_features()` và append vào `logs/requests.jsonl` (bọc `try/except` để lỗi ổ đĩa không ảnh hưởng phản hồi API; **không ghi raw SMS**).

### 5.3 Benchmark hiệu năng Online vs Batch & Kích thước mô hình
Đo thực tế trên `FastAPI TestClient` (100 request đơn lẻ, 10 batch × 10 tin, 10 batch × 50 tin; CPU local):

| Chế độ phục vụ | p50 / request | p95 / request | Thời gian TB / tin | Thông lượng ước tính | Kích thước artifact |
|---|---:|---:|---:|---:|---:|
| Online (`POST /predict`, 1 tin) | **1,53 ms** | **2,03 ms** | 1,53 ms/tin | ~654 tin/s | **202,8 KB** (`model.joblib`) |
| Batch 10 (`POST /predict/batch`) | **1,56 ms** | **2,03 ms** | 0,162 ms/tin | ~6.173 tin/s (~9,4×) | 202,8 KB |
| Batch 50 (`POST /predict/batch`) | **2,56 ms** | **2,68 ms** | **0,051 ms/tin** | **~19.608 tin/s (~30×)** | 202,8 KB |

![Benchmark độ trễ HTTP và thông lượng Online vs Batch](figures/07_serving_latency_benchmark.png)

*Hình 5.1: Độ trễ p50/p95 (A) và thông lượng tin nhắn/giây (B) giữa chế độ Online và Batch. Nhờ vector hóa TF-IDF hàng loạt, Batch 50 đạt thông lượng cao gấp ~30 lần Online trong khi độ trễ mỗi request chỉ 2,56 ms.*

- **Về nén mô hình (Model Compression):** Do sử dụng TF-IDF (`max_features=5000`) + Logistic Regression, kích thước artifact chưa nén đã rất nhỏ (**202,8 KB**) và độ trễ ~1,5 ms nên chưa cần lượng tử hóa (quantization) hay chuyển ONNX ở phạm vi hiện tại; nếu triển khai thiết bị nhúng có thể bật `joblib.dump(..., compress=3)` hoặc chuyển `float32`.

### 5.4 Log dự đoán ẩn danh và Đóng gói Docker
- Mỗi request vào `/predict` hoặc `/predict/batch` ghi 1 dòng JSON ẩn danh (`timestamp`, `n_chars`, `n_words`, `digit_ratio`, `upper_ratio`, `has_url`, `label`, `spam_probability`, `model_name`) vào `logs/requests.jsonl` — lỗi I/O log không bao giờ làm gián đoạn phản hồi API.
- `Dockerfile` dùng base `python:3.11-slim`, đặt `COPY requirements.txt` + `RUN pip install --no-cache-dir -r requirements.txt` trước `COPY src/ conf/ models/` để tận dụng layer cache (build lại sau khi sửa code chỉ ~20 giây). `.dockerignore` loại trừ `.git`, `data`, `logs`, `tests`, `.env*` và các file riêng tư.

---

## 6. Chất lượng, Kiểm thử và Giao diện tương tác

### 6.1 Giao diện tương tác (Swagger UI)
- Thay vì dựng một ứng dụng Frontend tách biệt (như Streamlit/Next.js) gây tăng chi phí bảo trì, API tự sinh giao diện **OpenAPI / Swagger UI** tại `http://localhost:8000/docs`, cho phép nhập trực tiếp tin nhắn kiểm thử `POST /predict`, `POST /predict/batch`, xem schema validation và kiểm tra `/health`, `/model`, `/drift`.

### 6.2 Bộ 41 bài kiểm thử tự động (`tests/`)
Toàn bộ 41 test chạy trong **1,49 giây** (`pytest -v`) với 40/41 test chạy hoàn toàn độc lập bằng fixture tổng hợp `small_df` (100 mẫu, ~15% spam) và `tmp_path` + `monkeypatch`:

| File test | Số lượng | Nội dung kiểm chứng trọng tâm |
|---|---:|---|
| `tests/test_data.py` | 4 | Đủ 5.574 dòng UCI (`@pytest.mark.slow`), nhãn hợp lệ, stratified split, tái lập theo seed |
| `tests/test_model.py` | 8 | Fit/predict/proba (`logreg` & `naive_bayes`), đủ 9 metric, `y_proba=None`, `threshold_sweep`, `compute_learning_curve`, xuất `evaluation_report.md`, model không hợp lệ |
| `tests/test_train.py` | 2 | `_append_history` tạo file chuẩn LF (không CRLF), tự migrate schema cột mới & append không rewrite thừa |
| `tests/test_registry_promote.py` | 4 | Logic `decide`, ghi nguyên tử `production.json` + `history.jsonl`, Promotion Gate chặn hồi quy & hỗ trợ `force=True` |
| `tests/test_drift.py` | 4 | Trích xuất 5 đặc trưng ẩn danh, KS-test (không drift vs drift), Chi-square (normal vs spam spike 80%), E2E `run_drift_check` |
| `tests/test_api.py` | 19 | `/health`, `/model`, `/drift`, `/metrics` (5 series Prometheus), `/predict` & `/predict/batch`, 10 ca validation `422`, fail-fast `RuntimeError`, **test bảo mật khẳng định log không chứa chuỗi SMS bí mật** |

### 6.3 Kiểm chứng độ bền khi thay đổi siêu tham số (Hydra Override)
- Khi tăng điều chuẩn (`models.logreg.C=1.0`, giảm `features.max_features=3000`): `logreg` trở nên bảo thủ quá mức (Precision `1.0000`, Recall tụt từ `0.8993 → 0.8188`, F1 giảm `0.9437 → 0.9004`); trong khi `naive_bayes` tăng nhẹ F1 (`0.9333 → 0.9366`) do giảm nhiễu từ n-gram hiếm.

---

## 7. Giám sát & Phát hiện Drift

### 7.1 Data Drift và Label Shift

- Khi huấn luyện, `train.py` lưu phân phối tham chiếu ẩn danh của 4.459 mẫu train vào `reports/reference_features.csv` (chỉ 5 cột số + `label`, không có cột `text`).
- `src/spam_detection/drift.py` chạy hai phép kiểm định thống kê (`scipy.stats`):
  1. **Feature Drift (KS 2 mẫu — `ks_2samp`):** Kiểm tra từng đặc trưng trong 5 đặc trưng (`n_chars`, `n_words`, `digit_ratio`, `upper_ratio`, `has_url`). Gắn cờ `drift_detected = True` khi tỷ lệ đặc trưng có `p < 0.05` đạt `>= 50%`.
  2. **Label Shift (Chi-square — `chisquare`):** So sánh tỷ lệ `ham`/`spam` dự đoán gần đây với tỷ lệ chuẩn 86,6% / 13,4% của tập train (`p < 0.05`).
- Kết quả xuất ra `reports/drift_latest.json`, phục vụ qua `GET /drift` và đồng bộ lên gauge `sms_drift_detected` (`0` hoặc `1`) của Prometheus.

![Phân tích Data Drift KS-test và Label Shift Chi-square](figures/08_drift_detection_analysis.png)

*Hình 7.1: Kiểm chứng thực tế `drift.py` giữa hai kịch bản lưu lượng — (A) Trên tập test bình thường, 0/5 đặc trưng bị drift (`KS <= 0.03`, `drift_detected = False`); trên kịch bản Spam Surge (250 tin gồm 120 spam thật + 80 spam chứa URL/chữ số + 50 ham), 5/5 đặc trưng vượt ngưỡng (`p < 0.05`, `drift_share = 1.0`, `drift_detected = True`). (B) Kiểm định Chi-square không báo động ở lưu lượng thường (`p = 0.202`, 12,1% spam) và lập tức phát hiện Label Shift ở Spam Surge (`p < 0.0001`, 75,2% spam).*

### 7.2 Prometheus, Grafana và Định hướng Cảnh báo

- **5 chỉ số Prometheus (`GET /metrics`):** `sms_predictions_total{label, model_name}`, `sms_request_latency_seconds{endpoint}`, `sms_input_chars`, `sms_model_info{model_name}`, `sms_drift_detected`.
- **Cấu hình scrape & trực quan hóa:** `monitoring/prometheus.yml` scrape `api:8000/metrics` mỗi 15 giây; `monitoring/grafana/dashboards/sms_spam.json` dựng sẵn 5 panel (*Predictions/min by Label*, *Inference Latency p95 (ms)*, *Total Predictions*, *Drift Status (0/1)*, *Spam Ratio*), tự động nạp khi chạy `docker compose up -d`.
- **Phân tách vai trò giữa Cảnh báo Drift và Quyết định Retrain (nguyên lý vận hành MLOps):**
  - Trong thực tế, **Data Drift (`drift_detected = 1`) đóng vai trò là cảnh báo theo dõi sớm (Warning / Cảnh báo vàng)** chứ không nên mù quáng tự động thay thế mô hình production ngay lập tức: phân phối độ dài tin nhắn có thể thay đổi theo mùa (lễ, khuyến mãi hợp lệ) mà không nhất thiết làm giảm chất lượng phân loại; ngược lại, một dạng lừa đảo mới viết ngắn giống tin `ham` (Concept Drift) có thể không gây lệch mạnh trên 5 đặc trưng thống kê nhưng lại làm tụt Recall khi đối chiếu nhãn thật.
  - Vì vậy trong pipeline hiện tại, `drift.py` phát tín hiệu cảnh báo (`reports/drift_latest.json`, `GET /drift`, gauge `sms_drift_detected`), còn mọi bản cập nhật mô hình sau khi bổ sung dữ liệu có nhãn đều bắt buộc đi qua **Promotion Gate (`promote.py`)** để chặn tuyệt đối nguy cơ đưa mô hình kém hơn lên production.
- **Cảnh báo (Alert) — trạng thái hiện tại:** Hệ thống đã xuất trạng thái nhị phân `sms_drift_detected` (0/1) lên panel Grafana; bước mở rộng tiếp theo là thêm file provisioning cảnh báo Grafana (`monitoring/grafana/provisioning/alerting/alerts.yml`) với 2 mức (Vàng: `sms_drift_detected == 1` hoặc tỷ lệ spam bất thường; Đỏ: độ trễ p95 vượt ngưỡng hoặc hiệu năng suy giảm khi có nhãn phản hồi).

---

## 8. Kiểm soát Vòng đời, Promotion Pipeline và Huấn luyện lại Khép kín

- **8.1 Cơ chế Promotion Gate & Atomic Registry (`promote.py` & `registry.py`):**
  - Công thức quyết định tại `decide(candidate_score, production_score, min_delta)`:
    - Nếu chưa có bản production (`production_score is None`) → **PROMOTE**.
    - Ngược lại tính `delta = candidate_score - production_score`: chỉ **PROMOTE** khi `delta >= min_delta` (mặc định `0.0` trên `f1_spam`); nếu `delta < min_delta` → **REJECT** và giữ nguyên mô hình đang phục vụ.
  - Khi duyệt, `set_production()` thực thi chuỗi cập nhật nguyên tử: sao chép `candidates/<run_id>.joblib` → `models/model.joblib` qua `tempfile` + `os.replace()` → cập nhật `models/registry/production.json` qua `os.replace()` → nối lịch sử vào `models/registry/history.jsonl` (có trường `previous_run_id` để truy vết dòng dõi) → ghi hồ sơ quyết định vào `reports/promotions/<run_id>.json`.
  - **Khả năng Rollback nhanh bằng CLI:** Vì mọi candidate cũ đều lưu nguyên vẹn trong `models/candidates/<run_id>.{joblib,json}`, kỹ sư có thể khôi phục bất kỳ phiên bản nào chỉ bằng một lệnh:
    `python -m spam_detection.promote --run-id <old_run_id> --force`.
- **8.2 Luồng Quyết định Promotion Gate & Vòng lặp Phản hồi Drift → Retrain:**

```mermaid
flowchart TD
    D1["drift.py chạy trên 500 request gần nhất"] --> D2{"Feature Drift >= 50%<br/>hoặc Label Shift p < 0.05?"}
    D2 -- "Không" --> OK["Trạng thái bình thường<br/>sms_drift_detected = 0"]
    D2 -- "Có" --> WARN["Cảnh báo theo dõi (Warning)<br/>sms_drift_detected = 1 · GET /drift"]
    WARN --> REV["Kiểm tra mẫu / bổ sung dữ liệu gán nhãn mới"]
    REV --> TR["Chạy lại python -m spam_detection.train"]
    TR --> GATE{"Promotion Gate (promote.py)<br/>candidate f1_spam - prod f1_spam >= min_delta?"}
    GATE -- "PASS (hoặc --force)" --> PROM["Atomic os.replace:<br/>models/model.joblib + production.json<br/>Lưu history.jsonl & promotions/<run_id>.json"]
    GATE -- "REJECT" --> KEEP["Chặn hồi quy — Giữ bản Production cũ<br/>Lưu bằng chứng promotions/<run_id>.json"]
```

  - Đường ống giám sát khép kín vòng đời mô hình theo 4 bước: (1) `api.py` ghi `logs/requests.jsonl` ẩn danh → (2) `python -m spam_detection.drift` đối chiếu 500 request gần nhất với `reports/reference_features.csv` → (3) khi `drift_detected = True`, `GET /drift` & gauge `sms_drift_detected = 1` phát cảnh báo theo dõi → (4) sau khi rà soát/bổ sung dữ liệu SMS mới có gán nhãn, chạy lại `python -m spam_detection.train` để candidate mới đi qua Promotion Gate trước khi thay thế bản production. *(Lưu ý: hiện tại API nạp model lúc khởi động nên cần restart container sau khi promote; bước mở rộng ưu tiên cao là bổ sung endpoint `POST /reload` cho phép nạp nóng không gián đoạn.)*
- **8.3 Khả năng tái lập (`dvc.yaml` & Hydra) và lý do không dùng Airflow:**
  - Toàn bộ pipeline `download → train` có thể tái lập bằng Hydra CLI hoặc theo đồ thị phụ thuộc `dvc.yaml`. Do thời gian train < 2 giây trên CPU với tập dữ liệu tĩnh, việc triển khai Apache Airflow sẽ gây dư thừa hạ tầng; ở môi trường production thực tế, chỉ cần gắn lịch `cron` hoặc GitHub Actions `schedule` gọi `python -m spam_detection.drift` để kích hoạt retrain khi cần.

---

## 9. Pipeline CI/CD và Truyền Artifact

Pipeline kiểm định tự động được thiết kế theo **3 lớp cổng nối tiếp** (từ máy cục bộ lên GitHub Actions với quyền tối thiểu `permissions: contents: read`), đảm bảo **artifact được kiểm thử ở Job 1 chính là artifact được đóng gói và smoke test ở Job 2**:

| Lớp / Job | Tác nhân kích hoạt | Chuỗi bước thực thi tuần tự | Đầu ra / Điều kiện qua cổng |
|---|---|---|---|
| **Lớp 0: Local Pre-commit** (`.pre-commit-config.yaml`) | Trước mỗi `git commit` | `trailing-whitespace` → `end-of-file-fixer` → `check-yaml` → `check-added-large-files` → `ruff` → `ruff-format` | 6/6 hook PASS, chặn rác/YAML lỗi/file lớn trước khi lên Git |
| **Lớp 1: CI Job `test`** (`.github/workflows/ci.yaml`) | `push` / `pull_request` vào `main` | Setup Python 3.11 (cache pip) → `pip install -r requirements.txt` & `-e .` → `ruff check` & `ruff format --check` → `python -m spam_detection.data` → `pytest -v` (41 tests) → `docker compose config -q` → `python -m spam_detection.train` → đẩy `evaluation_report.md` vào `$GITHUB_STEP_SUMMARY` → `upload-artifact` (`reports/`, `models/`) | Toàn bộ 41 test & Compose YAML hợp lệ; xuất báo cáo trực tiếp trên giao diện PR và truyền artifact `model` sang Job 2 |
| **Lớp 2: CI Job `docker`** (`needs: test`) | Chỉ chạy sau khi Job `test` xanh | Checkout → `download-artifact` (`models/`, **không train lại**) → `docker build -t sms-spam-api .` → chạy container cổng `8000` → poll `/health` tối đa 20 lần → smoke test thực tế 6 endpoint (`/health`, `/model`, `/metrics` chứa `sms_model_info`, `/drift`, `POST /predict`, `POST /predict/batch`) → dọn container | Xác nhận Docker image tự khởi động được, nạp đúng artifact từ Job 1 và phục vụ trọn vẹn 6 API |

- **Quy trình nhánh & cộng tác (`CONTRIBUTING.md`):** 4 nhánh `feat/*` độc lập, mọi thay đổi hợp nhất vào `main` đều đi qua Pull Request và yêu cầu CI xanh + review chéo.

---

## 10. Kết quả Demo và Kiểm chứng Tổng hợp

Toàn bộ kịch bản end-to-end đã được thực thi và quan sát trực tiếp trên máy local (Windows Python 3.12 `.venv` + Docker Desktop Linux Python 3.11):

| Kịch bản kiểm chứng | Lệnh thực thi | Kết quả quan sát thực tế | Trạng thái |
|---|---|---|---|
| **1. Lint & Pre-commit** | `ruff check .`, `ruff format --check .`, `pre-commit run --all-files` | 0 lỗi, 16 file đúng chuẩn, 6/6 hook pass | **PASS** |
| **2. Bộ test tự động** | `pytest -v` | **41 passed**, 0 failed trong **1,49s** | **PASS** |
| **3. Train & Promotion Gate (Lần 1)** | `python -m spam_detection.train` | LogReg F1 = **0.9437** (PR-AUC 0.9797) → **PROMOTED** vào `production.json` & `model.joblib` | **PASS** |
| **4. Promotion Gate chặn hồi quy (Lần 2)** | `python -m spam_detection.train models.logreg.C=1.0 features.max_features=3000` | LogReg F1 tụt còn **0.9004** (`delta = -0.0433`) → **REJECTED**, giữ nguyên bản `0.9437` | **PASS** |
| **5. Docker Compose YAML** | `docker compose config -q` | Mã thoát `0` (hợp lệ cả 3 service `api`, `prometheus`, `grafana`) | **PASS** |
| **6. Docker Build & 6 Endpoint API** | `docker build` + container gọi `/health`, `/model`, `/predict`, `/predict/batch`, `/metrics`, `/drift` | Build sạch (`BUILD_EXIT=0`); `/predict` `1,36 ms` (spam `0.9705`), `/predict/batch` `0,91 ms`; `/metrics` xuất đủ 5 series; log container không chứa text SMS | **PASS** |
| **7. Live Drift Detection từ Container** | `python -m spam_detection.drift` → `GET /drift` | Đọc `logs/requests.jsonl` ẩn danh, so 4.459 mẫu tham chiếu, xuất `reports/drift_latest.json` và `/drift` trả JSON live | **PASS** |
| **8. Tái lập xuyên nền tảng** | Train trong Docker (Linux Python 3.11) vs Local (Windows Python 3.12) | Khớp tuyệt đối nhãn dự đoán, CM (`[[965,1],[15,134]]`), Precision (`0.9926`), Recall (`0.8993`), F1 (`0.9437`) | **PASS** |

---

## 11. Đối chiếu Yêu cầu và Checklist Môn học

| Nhóm yêu cầu MLOps (IT5414) | Nơi đáp ứng trong repo | Trạng thái | Ghi chú / Lý do nếu chưa áp dụng |
|---|---|---|---|
| **Quản lý mã nguồn (Git)** | 4 nhánh `feat/*`, `CONTRIBUTING.md`, `.gitignore`, `.pre-commit-config.yaml` | Đạt | Cần thao tác bật Branch Protection trên GitHub UI sau khi merge PR |
| **Quản lý dữ liệu & Pipeline (DVC)** | `dvc.yaml`, `.dvcignore`, `src/spam_detection/data.py` | Đạt 1 phần | Đã có `dvc.yaml`; chưa chạy `dvc init` / `dvc repro` sinh `dvc.lock` do chưa cài `dvc` trên host |
| **Tái lập cấu hình & môi trường** | `conf/config.yaml` (Hydra), `requirements.txt` (pinned), `environment.yaml` | Đạt | `conda env create` chưa chạy thử trên host (chưa cài conda); Python 3.11 đã kiểm chứng qua Docker |
| **Đóng gói Docker & Compose** | `Dockerfile`, `.dockerignore`, `docker-compose.yml` | Đạt | Đã kiểm chứng build, 6 endpoint & train trong container; chưa mở UI Grafana trực tiếp |
| **Kiểm thử tự động & Lint** | `tests/` (6 file, 41 tests), `pyproject.toml` (`ruff`, `pytest`) | Đạt | 41/41 passed (~1,5s), bao phủ cả bảo mật log & Promotion Gate |
| **CI/CD** | `.github/workflows/ci.yaml` (2 job `test` + Job Summary → `docker`) | Đạt | Chờ push nhánh mới nhất để quan sát CI xanh cho 41 tests |
| **Triển khai Online & Batch** | `src/spam_detection/api.py` (`/predict`, `/predict/batch`, `lifespan`) | Đạt | p50 ~1,53 ms (Online), ~0,051 ms/tin (Batch 50) |
| **Nén mô hình** | *(Không áp dụng ở bản v1/v2)* | Chưa làm | TF-IDF + LogReg đã rất gọn (**202,8 KB**, ~1,5 ms CPU); có thể bổ sung `joblib compress=3` / `float32` ở bản sau |
| **Giám sát Drift & Logs** | `src/spam_detection/drift.py`, `logs/requests.jsonl` (ẩn danh), `/metrics`, `monitoring/` | Đạt | KS 2 mẫu + Chi-square + Prometheus + Grafana dashboard |
| **Cảnh báo (Alert)** | Gauge `sms_drift_detected` (0/1) trên Grafana | Đạt 1 phần | Chưa cấu hình file `monitoring/alerts.yml` & Alertmanager |
| **Huấn luyện phân tán / GPU / Airflow / K8s** | *(Ngoài phạm vi)* | Không áp dụng | Bài toán SMS nhẹ trên CPU (<2s train), tránh over-engineering |

---

## 12. Kết luận & Hướng phát triển

- **Kết quả đạt được:** Nhóm đã xây dựng hoàn chỉnh một hệ thống **MLOps Level 2 gọn nhẹ trên CPU** cho bài toán phát hiện SMS Spam, đảm bảo vòng đời mô hình **lặp lại được và kiểm chứng được**: tách cấu hình bằng Hydra (`seed=42`), Logistic Regression đạt **F1 = 0.9437** (`PR-AUC = 0.9797`, chỉ 1 FP/966 ham, tối ưu tới `F1 = 0.9521` tại ngưỡng `0.30`), Model Registry + Promotion Gate chặn thành công hồi quy (`delta = -0.0433`), 41 bài kiểm thử tự động (~1,5s), Serving Online & Batch độ trễ ~1,5 ms đóng gói bằng Docker/Compose, giám sát Prometheus/Grafana và phát hiện Data/Label Drift bảo vệ quyền riêng tư.
- **Hạn chế hiện tại:**
  1. Tập dữ liệu UCI cũ (~2012), chỉ có tiếng Anh, quy mô nhỏ (539 tin spam duy nhất trong tập train), có 22,15% mẫu spam test trùng với tập train và hiện chia 2 tập `train/test` 80/20 (chưa tách riêng tập `val` cho việc chọn ngưỡng độc lập).
  2. Serving API hiện nạp model 1 lần trong `lifespan` (chưa có `POST /reload` để nạp nóng không cần restart sau khi promote); Promotion Gate hiện kiểm tra đơn tiêu chí `f1_spam` (chưa ràng buộc đồng thời `specificity` / `latency`).
  3. Chưa chạy kiểm chứng thực tế `dvc repro` (`dvc.lock` / checksum SHA-256), `conda env create`, giao diện Grafana live, chưa có script giả lập lưu lượng + nhãn trễ (`replay`) và chưa cấu hình provisioning luật cảnh báo Grafana (`alerts.yml`).
- **Hướng phát triển ưu tiên:**
  1. Bổ sung endpoint `POST /reload` (hot-reload artifact), mở rộng Promotion Gate đa tiêu chí (`f1_spam` + `specificity >= 0.99`) và thêm file provisioning cảnh báo 2 mức (`alerts.yml`) cho Grafana.
  2. Tách 3 tập `train / val / test` để chọn ngưỡng tối ưu trên `val`, bổ sung script phát lại lưu lượng giả lập kèm nhãn trễ (`/feedback`) để đánh giá định lượng hiệu năng trước/sau tái huấn luyện.
  3. Mở rộng sang dữ liệu SMS tiếng Việt/đa ngữ, hoàn thiện `dvc.lock` kèm checksum SHA-256 và benchmark nén artifact (`joblib compress` / `float32` / ONNX).

---

## Phụ lục

### A. Phân công thành viên

| Họ tên | MSSV | Nhánh chính | Phạm vi phụ trách |
|---|---|---|---|
| **Khổng Lê Cường** | 20260095E | `feat/cuong-env` | Thiết lập repo, môi trường (`environment.yaml`, `requirements.txt`, `pre-commit`, `ruff`), kiến trúc, tổng hợp báo cáo & `README.md` |
| **Ngô Việt Bắc** | 20260102E | `feat/bac-data-train` | Dữ liệu (`data.py`), mô hình (`model.py`), đánh giá (`evaluate.py`), huấn luyện Hydra (`train.py`, `conf/config.yaml`), Registry/Promotion Gate |
| **Nguyễn Thế Anh** | 20260266E | `feat/anh-api-docker` | Serving FastAPI (`api.py`), `Dockerfile`, `docker-compose.yml`, Prometheus/Grafana & kiểm thử container |
| **Hà Ngọc Huy** | 20260084E | `feat/huy-test-ci` | Bộ kiểm thử 41 tests (`tests/`), mở rộng metric & `evaluation_report.md`, Drift Detection (`drift.py`) & GitHub Actions CI |

### B. Cách chạy lại toàn bộ dự án (PowerShell / Bash)

```bash
# 1. Tạo môi trường (conda hoặc venv)
conda env create -f environment.yaml && conda activate sms-spam
# Hoặc: python -m venv .venv && pip install -r requirements.txt && pip install -e .

# 2. Tải dữ liệu và huấn luyện (kèm Threshold Sweep, Learning Curve & Promotion Gate)
python -m spam_detection.data
python -m spam_detection.train

# 3. Kiểm tra chất lượng mã và chạy toàn bộ 41 test
ruff check . && ruff format --check .
pytest -v

# 4. Chạy trọn bộ API (:8000) + Prometheus (:9090) + Grafana (:3000)
docker compose up -d --build

# 5. Chạy kiểm tra Data/Label Drift trên log ẩn danh
python -m spam_detection.drift
```

### C. Tài liệu tham khảo

- T. A. Almeida, J. M. G. Hidalgo, A. Yamakami, *"Contributions to the Study of SMS Spam Filtering: New Collection and Results"*, ACM Symposium on Document Engineering (DocEng), 2011. UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>
- scikit-learn (`Pipeline`, `TfidfVectorizer`, `LogisticRegression`, `MultinomialNB`): <https://scikit-learn.org/stable/>
- Hydra (Configuration Management): <https://hydra.cc/docs/intro/>
- FastAPI & Pydantic: <https://fastapi.tiangolo.com/>
- DVC (Data Version Control): <https://dvc.org/doc>
- SciPy Statistical Functions (`ks_2samp`, `chisquare`): <https://docs.scipy.org/doc/scipy/reference/stats.html>
- Prometheus & Grafana: <https://prometheus.io/docs/> · <https://grafana.com/docs/>
