# Báo Cáo Tổng Hợp Dự Án: SMS Spam Detection – MLOps (IT5414)

> **Tài liệu sống (Living Report):** Báo cáo này tổng hợp toàn bộ kiến trúc, công nghệ, mô hình, siêu tham số, dữ liệu kiểm thử, kết quả thực nghiệm và nhận xét kỹ thuật của dự án.
> **Quy tắc bảo trì:** Mọi thay đổi về source code, cấu hình (`conf/config.yaml`), bộ test, CI/Docker hoặc mỗi lần chạy lại huấn luyện (`python -m spam_detection.train`) đều **phải cập nhật lại báo cáo này** theo hướng dẫn trong [WORKLOG_TODO.md](../WORKLOG_TODO.md).

- **Cập nhật lần cuối:** 2026-12-19 (15:20 GMT+7)
- **Nhánh / Commit đối chiếu:** `feat/cuong-env` (`f9ee04b` + nâng cấp 3 lớp `ham/spam/smishing`, đa nguồn UCI + Mendeley `Dataset_10191.csv` + `data/incoming/`, tiền xử lý 2 tầng `preprocess.py`, chia 3 tập `train/val/test` 70/15/15, `POST /reload`, 50/50 pytest, chưa commit) — `origin/main` đang ở `d2facb1`
- **Repository:** https://github.com/KLCuong863/SMS-Spam-Detection

---

## 1. Thông Tin Chung & Phân Công Nhóm

### 1.1 Mục tiêu dự án
Xây dựng một **pipeline MLOps tự động và tái lập được (reproducible)** cho bài toán phân loại tin nhắn SMS tiếng Anh (`ham` vs `spam`): từ tải dữ liệu, chia tập stratified, huấn luyện & so sánh mô hình, ghi báo cáo đánh giá tự động, kiểm thử đơn vị/tích hợp, đóng gói Docker, phục vụ REST API đến kiểm tra liên tục trên GitHub Actions. Dự án **ưu tiên quy trình kỹ thuật chuẩn và khả năng tái lập** (cố định seed, pin version, tách config khỏi code, tự động hóa test/CI) hơn là tối ưu mô hình phức tạp.

### 1.2 Thành viên và phạm vi phụ trách

| Họ tên | MSSV | Nhánh làm việc | Vai trò & File sở hữu chính |
|---|---|---|---|
| **Khổng Lê Cường** | 20260095E | `feat/cuong-env` | Thiết lập repository & môi trường (`environment.yaml`, `requirements.txt`, `pyproject.toml`, `.gitignore`, `.dockerignore`, `.pre-commit-config.yaml`, `CONTRIBUTING.md`, `AGENTS.md`), tổng hợp `README.md` |
| **Ngô Việt Bắc** | 20260102E | `feat/bac-data-train` | Pipeline dữ liệu & huấn luyện (`data.py`, `model.py`, `evaluate.py`, `train.py`, `conf/config.yaml`) |
| **Nguyễn Thế Anh** | 20260266E | `feat/anh-api-docker` | Serving API & đóng gói container (`api.py`, `Dockerfile`, kiểm thử container) |
| **Hà Ngọc Huy** | 20260084E | `feat/huy-test-ci` | Bộ kiểm thử (`tests/`), CI 2-job (`.github/workflows/ci.yaml`), mở rộng metric xác suất & xuất báo cáo Markdown tự động (`fd97801`) |

---

## 2. Tổng Hợp Các Hạng Mục Đã Thực Hiện

| Giai đoạn / Nhánh | Commit HEAD | Hạng mục đã hoàn thành | Trạng thái |
|---|---|---|---|
| Khởi tạo dự án v1 (`main`) | `1ca3d9e`, `8596683` | Dựng cấu trúc `src`-layout hoàn chỉnh, chạy end-to-end pipeline đầu tiên, bổ sung bộ đặc tả công việc trong `works/` | Đã merge `origin/main` |
| **Task 1:** `feat/cuong-env` | `aff7043` | Pin toàn bộ dependency trong `requirements.txt`, tạo `environment.yaml` (Python 3.11), `pyproject.toml`, `CONTRIBUTING.md`, cài & kiểm chứng 6 hook `pre-commit`, cấu hình `.gitignore` loại trừ dữ liệu/model/artifact/file riêng tư, bổ sung `AGENTS.md` | Đã push & merge `origin/main` |
| **Task 2:** `feat/bac-data-train` | `b20679d` | Chuẩn hóa hợp đồng giao diện (`download`, `load_data`, `split` trả `(train_df, test_df)`, `build_pipeline(name, cfg)`, `evaluate(y_true, y_pred, y_proba)`), phẳng hóa `conf/config.yaml` (`seed`, `test_size`, `threshold`), `@hydra.main(config_path="../../conf")`, fallback W&B an toàn không crash | Đã push & merge `origin/main` |
| **Task 3:** `feat/anh-api-docker` | `b61aaf0` | Refactor `api.py` dùng FastAPI `lifespan` nạp `models/model.joblib` 1 lần vào `app.state` (báo `RuntimeError` rõ ràng nếu thiếu model), `GET /health` trả `model_name`, `POST /predict` làm tròn xác suất 4 chữ số & không log nội dung SMS; tối ưu `Dockerfile` giữ cache `pip install` & hỗ trợ train trong container; cập nhật `.dockerignore` | Đã push & merge `origin/main` |
| **Task 4:** `feat/huy-test-ci` | `73a9f90` | Viết bộ test độc lập bằng fixture tổng hợp `small_df` (100 mẫu), đánh dấu `@pytest.mark.slow` cho test đọc file UCI thật, cô lập test API bằng `tmp_path` + `monkeypatch` + `with TestClient(app)`; tách `.github/workflows/ci.yaml` thành 2 job `test` → `docker` (truyền artifact `model`, cấp quyền tối thiểu `contents: read`) | Đã push & merge `origin/main` |
| **Mở rộng Đánh giá:** `feat/huy-test-ci` | `fd97801` | Bổ sung 4 metric mới (`specificity`, `roc_auc`, `pr_auc`, `log_loss`) với `zero_division=0` & guard `y_proba=None`; thêm `save_evaluation_report()` tự động sinh `reports/evaluation_report.md`; tự động mở rộng cột `metrics_history.csv`; thêm 2 unit test mới | Đã push `origin/feat/huy-test-ci` (chưa merge vào `main`) |
| **Hoàn thiện Mức 1 (đối chiếu chuẩn MLOps):** `feat/cuong-env` | `95e94f3` | Sửa bug rewrite lặp trong `_append_history()` + `lineterminator="\n"` + thêm `tests/test_train.py`; nâng cấp `api.py` thêm `latency_ms` & `POST /predict/batch` (1–256 tin, validate 422); thêm CI Job Summary (`$GITHUB_STEP_SUMMARY`) & smoke test `/predict/batch`; thêm `.env.example`; nâng cấp câu từ & sơ đồ Mermaid tô màu trong `README.md`, đồng bộ `works/nguyentacchung.md`; kiểm chứng đầy đủ Docker build & 6/6 API smoke test | Đã push `origin/feat/cuong-env` |
| **Nâng cấp Mức 2 (MLOps Level 2 trên CPU):** `feat/cuong-env` | *(đã push `origin/feat/cuong-env`)* | Thêm **Model Registry + Promotion Gate** (`registry.py`, `promote.py`, ghi nguyên tử `production.json`, chặn hồi quy chất lượng); thêm **Prometheus `/metrics` + `/model` + `/drift`**, `monitoring/` (Prometheus + Grafana dashboard) & `docker-compose.yml`; thêm **Data & Label Drift Detection** ẩn danh bằng KS-test + Chi-square (`drift.py`, không lưu raw SMS); thêm **Threshold Sensitivity Sweep** (`0.30/0.40/0.50/0.60`) vào `evaluation_report.md`; thêm `dvc.yaml` + `.dvcignore`; nâng tổng bộ test lên **40/40 tests** | Đã kiểm chứng & push `origin/feat/cuong-env` |

---

## 3. Kiến Trúc Hệ Thống & Thiết Kế Pipeline MLOps Đầu-Cuối

### 3.1 Sơ đồ luồng Pipeline tổng thể & CI/CD

```mermaid
flowchart LR
    UCI[("UCI SMS Archive (.zip)<br/>5,574 SMS")] --> DATA["[1] Data Pipeline<br/>data.py: download · load · split 80/20"]
    CFG["Control Plane<br/>conf/config.yaml (Hydra) · dvc.yaml"] --> TRAIN
    DATA --> TRAIN["[2] Train & Eval Pipeline<br/>sklearn Pipeline(TF-IDF -> LogReg/NB)"]
    TRAIN --> EVAL["evaluate.py<br/>8 metrics · threshold_sweep · learning_curve"]
    EVAL --> REP["reports/<br/>JSON · CSV · Markdown · reference_features"]
    TRAIN --> PROMO{"[3] Promotion Gate<br/>promote.py: delta >= min_delta?"}
    PROMO -- "Có (atomic os.replace)" --> ART[("registry/production.json<br/>models/model.joblib")]
    PROMO -- "Không (chặn hồi quy)" --> KEEP["Giữ bản production cũ"]
    ART --> API["[5] Serving Pipeline (api.py)<br/>lifespan · /predict · /batch · /model · /metrics · /drift"]
    API --> MON["[6] Monitoring Stack<br/>Prometheus :9090 -> Grafana :3000"]
    API --> DRIFT["[6] Drift Pipeline (drift.py)<br/>KS 2 mẫu + Chi2 trên logs/requests.jsonl ẩn danh"]
    DRIFT -. "drift_detected = True -> Retrain" .-> DATA
    CI["[4] CI/CD Pipeline (.github/workflows/ci.yaml)"] -.-> |"Job 1: test (41 tests + summary) -> Job 2: docker (6 API smoke)"| API

    classDef data fill:#E3F2FD,stroke:#1565C0,color:#0D47A1
    classDef cfg fill:#FFFDE7,stroke:#F9A825,color:#5D4037
    classDef train fill:#F3E5F5,stroke:#6A1B9A,color:#4A148C
    classDef serve fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20
    classDef monitor fill:#FFF3E0,stroke:#E65100,color:#BF360C
    class UCI,DATA data
    class CFG,PROMO cfg
    class TRAIN,EVAL,REP,ART,KEEP train
    class API serve
    class MON,DRIFT,CI monitor
```

### 3.2 Đặc tả chi tiết 6 giai đoạn Pipeline MLOps (Stage Contract)

| Giai đoạn Pipeline | Entry Point / Module | Đầu vào chính | Tham số kiểm soát (`conf/config.yaml`) | Đầu ra & Artifact | Cổng kiểm chứng & Cơ chế an toàn |
|---|---|---|---|---|---|
| **[1] Data Pipeline** | `python -m spam_detection.data` (`data.py`, `dvc.yaml:download`) | URL UCI Archive `.zip` | `data.url`, `data.raw_dir`, `data.file_name`, `test_size=0.2`, `seed=42` | `data/raw/SMSSpamCollection` (5.574 dòng), `train_df` (4.459), `test_df` (1.115) | Kiểm tra schema nhãn `{"ham","spam"}`, tỷ lệ stratified lệch < 0,05, tái lập 100% theo `seed` (`test_data.py`) |
| **[2] ML Feature & Train Pipeline** | `python -m spam_detection.train` (`model.py`, `train.py`, `evaluate.py`, `dvc.yaml:train`) | `train_df`, `test_df` | `features.*` (TF-IDF), `models.{logreg,naive_bayes}`, `threshold=0.5`, `train.threshold_sweep`, `train.learning_curve_fractions` | `models/candidates/<run_id>.{joblib,json}`, `reports/metrics.json`, `metrics_history.csv`, `evaluation_report.md`, `confusion_matrix_*.csv`, `reference_features.csv` | `TfidfVectorizer` bọc trong `sklearn.Pipeline` (chống data leakage); `_append_history` ghi chuẩn LF tự migrate schema; W&B fallback không crash nếu thiếu key |
| **[3] Promotion Gate & Registry** | `promote.py` + `registry.py` (tự động cuối `train.py` hoặc CLI `python -m spam_detection.promote`) | Candidate `f1_spam` vs `models/registry/production.json` | `promote.metric=f1_spam`, `promote.min_delta=0.0`, `promote.force=false` | `models/model.joblib`, `models/registry/production.json`, `history.jsonl`, `reports/promotions/<run_id>.json` | Chặn tuyệt đối ứng viên hồi quy (`delta < min_delta` → REJECT); sao chép & ghi JSON nguyên tử qua `tempfile` + `os.replace` tránh đọc file dở |
| **[4] CI/CD Delivery Pipeline** | `.pre-commit-config.yaml`, `.github/workflows/ci.yaml`, `Dockerfile` | Git push / PR lên `main` | Python `3.11`, pinned `requirements.txt`, `permissions: contents: read` | CI Job Summary (`evaluation_report.md`), artifacts `reports` & `model`, Docker image `sms-spam-api` | 6 hook pre-commit → Job 1 `test` (ruff + 41 pytest + `docker compose config -q` + train) → truyền artifact `model` sang Job 2 `docker` smoke test 6 endpoint |
| **[5] Serving Pipeline** | `uvicorn spam_detection.api:app` (`api.py`, `docker-compose.yml`) | `MODEL_PATH` (`models/model.joblib`), HTTP JSON (`text` / `texts`) | `MODEL_PATH`, `LOG_PATH`, `DRIFT_REPORT_PATH` | Phản hồi JSON (`label`, `spam_probability`, `model_name`, `latency_ms`), `/metrics` (5 Prometheus series), `logs/requests.jsonl` ẩn danh | `lifespan` nạp model 1 lần và **fail-fast** (`RuntimeError`) nếu thiếu artifact; Pydantic validate `422` (1–5.000 ký tự, batch 1–256); lỗi I/O log không làm sập request; **0% lưu raw SMS** |
| **[6] Monitoring & Drift Feedback Loop** | `python -m spam_detection.drift` (`drift.py`), `monitoring/prometheus.yml`, `monitoring/grafana/` | `reports/reference_features.csv` + `logs/requests.jsonl` (cửa sổ gần nhất) | `drift.window=500`, `drift.p_value=0.05`, `drift.share_threshold=0.5` | `reports/drift_latest.json`, `GET /drift`, gauge `sms_drift_detected` (0/1), dashboard 5 panel Grafana | KS 2 mẫu trên 5 đặc trưng ẩn danh + Chi-square label shift; trả `status: "insufficient_data"` an toàn khi chưa có log; `drift_detected=True` kích hoạt vòng chạy lại Stage [1]..[3] |

### 3.3 Ba tuyến Pipeline vận hành cốt lõi
1. **Tuyến Offline Training & Governance (`data → train → eval → promote → registry`):** Đảm bảo mọi lần chạy đều được ghi lại cấu hình Hydra (`outputs/`), không rò rỉ dữ liệu test vào bộ TF-IDF, tự động sinh báo cáo đánh giá đa góc nhìn (8 metrics + quét ngưỡng + Learning Curve), và chỉ cập nhật bản production khi vượt qua cổng Promotion Gate bằng cơ chế ghi nguyên tử.
2. **Tuyến Serving & Closed-Loop Monitoring (`artifact → FastAPI → Prometheus/Grafana + Drift`):** Phục vụ song song **Online** (`POST /predict`, p50 ~1,53 ms) và **Batch** (`POST /predict/batch`, batch 50 đạt p50 ~2,56 ms ~ 0,051 ms/tin), đồng thời tách sạch nhánh ghi log thành 5 đặc trưng số ẩn danh để `drift.py` đối chiếu phân phối với tập train mà không xâm phạm quyền riêng tư người dùng.
3. **Tuyến CI/CD Verification & Artifact Handoff (`pre-commit → Job test → Job docker`):** Ngăn lỗi ngay từ máy lập trình viên (6 hook), sau đó trên GitHub Actions kiểm định mã + dữ liệu + 41 tests + Compose config + train sinh artifact ở Job 1 rồi chuyển thẳng artifact `model` sang Job 2 để build Docker và smoke test 6 endpoint — bảo đảm artifact được kiểm thử chính là artifact đóng gói.

### 3.4 Hợp đồng giao diện giữa các module (`src/spam_detection/`)

| Module | Hàm / Endpoint chính | Đầu vào → Đầu ra |
|---|---|---|
| `data.py` | `download(raw_dir)` / `load_data(path)` / `split(df, test_size, seed)` | Tải giải nén `SMSSpamCollection` → DataFrame `(label, text)` 5.574 dòng → `(train_df, test_df)` stratified |
| `model.py` | `build_pipeline(name, cfg)` | `name ∈ {"logreg", "naive_bayes"}` → `sklearn.Pipeline([("tfidf", TfidfVectorizer), ("clf", ...)])` |
| `evaluate.py` | `evaluate(y_true, y_pred, y_proba=None)` / `threshold_sweep(...)` / `compute_learning_curve(...)` / `save_evaluation_report(summary, path)` | Dict 9 trường (`precision`, `recall`, `f1`, `specificity`, `accuracy`, `roc_auc`, `pr_auc`, `log_loss`, `confusion_matrix`), quét ngưỡng `0.3–0.6`, Learning Curve `25–100%` & xuất Markdown |
| `registry.py` / `promote.py` | `get_production`, `set_production`, `evaluate_and_promote` | Model registry dạng file (`models/registry/production.json` ghi nguyên tử `os.replace`, `history.jsonl`) & Promotion Gate chặn candidate có `f1_spam` kém hơn bản hiện tại |
| `drift.py` | `extract_text_features`, `detect_feature_drift`, `detect_label_shift`, `run_drift_check` | Kiểm định KS 2 mẫu trên 5 đặc trưng ẩn danh (`n_chars`, `n_words`, `digit_ratio`, `upper_ratio`, `has_url`) + Chi-square cho tỷ lệ `ham`/`spam` → `reports/drift_latest.json` |
| `train.py` | `@hydra.main(config_path="../../conf", config_name="config")` | Huấn luyện cả 2 model, lưu `reference_features.csv`, quét ngưỡng, tính Learning Curve, chạy Promotion Gate, xuất `reports/evaluation_report.md` & `metrics.json` |
| `api.py` | `GET /health`, `/model`, `/metrics`, `/drift`; `POST /predict`, `/predict/batch` | Nạp model 1 lần qua `lifespan`, xuất chỉ số Prometheus, ghi log metadata ẩn danh (zero raw SMS), trả `latency_ms` |

---

## 4. Công Nghệ, Framework & Phiên Bản Sử Dụng

| Nhóm | Công nghệ / Thư viện | Phiên bản (Pinned) | Vai trò cụ thể |
|---|---|---|---|
| **Ngôn ngữ & Môi trường** | Python / conda / venv | Python 3.11 (target: `environment.yaml`, Docker, CI); Python 3.12.2 (local `.venv`) | Cô lập môi trường chạy, không yêu cầu GPU |
| **Xử lý dữ liệu & ML** | `numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib` | `1.26.4`, `2.2.3`, `1.14.1`, `1.5.2`, `1.4.2` | Đọc dữ liệu, chia stratified, vector hóa TF-IDF, huấn luyện & đánh giá, lưu/nạp artifact |
| **Quản lý cấu hình** | `hydra-core`, `omegaconf` | `1.3.2`, `2.3.0` | Tách toàn bộ siêu tham số ra `conf/config.yaml`, hỗ trợ override từ CLI và lưu log config từng lần chạy trong `outputs/` |
| **Phục vụ & Giám sát** | `fastapi`, `pydantic`, `uvicorn`, `prometheus-client` | `0.115.6`, `2.10.4`, `0.32.1`, `0.21.1` | REST API chuẩn OpenAPI (`/docs`), validation 422, lifespan nạp model 1 lần, xuất `/metrics` Prometheus + Grafana |
| **Kiểm thử & Chất lượng code** | `pytest`, `httpx`, `ruff`, `pre-commit` | `8.3.4`, `0.28.1`, `0.8.4`, `4.0.1` | 50 unit, preprocess & API test, lint/format chuẩn PEP8 (line-length 100), 6 hook tự động trước commit |
| **Đóng gói, Pipeline & CI/CD** | Docker (`python:3.11-slim`), Docker Compose, `dvc.yaml`, GitHub Actions | Docker 28.3.0, Prometheus v2.55.1, Grafana 11.3.0 | Tận dụng layer cache, `docker-compose.yml` (API+Prometheus+Grafana), `dvc.yaml` 2 stage, CI 2 job (`test` + Job Summary → `docker`) |
| **Theo dõi thực nghiệm** | File JSON/CSV/MD + Weights & Biases (tùy chọn) | `wandb==0.19.1` (optional) | Mặc định log ra `reports/`; nếu bật `wandb.enabled=true` mà thiếu key/gói thì cảnh báo và tiếp tục an toàn |

---

## 5. Dữ Liệu Huấn Luyện & Dữ Liệu Kiểm Thử

### 5.1 Tập dữ liệu thật (UCI SMS Spam Collection)
- **Nguồn:** UCI Machine Learning Repository (`https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip`), file `SMSSpamCollection` (tab-separated, không header, 2 cột `label` và `text`).
- **Quy mô & phân bố lớp:** Tổng **5.574 tin nhắn** tiếng Anh:
  - `ham` (bình thường): **4.827 mẫu** (**86,60%**)
  - `spam` (rác/quảng cáo): **747 mẫu** (**13,40%**)
- **Chiến lược chia dữ liệu:** Stratified 80/20 với `random_state = 42`:
  - **Tập train:** **4.459 mẫu** (~598 spam, ~3.861 ham)
  - **Tập test:** **1.115 mẫu** (**149 spam**, **966 ham** — tỷ lệ spam 13,36%, khớp sát tập gốc)
- **Chống rò rỉ dữ liệu (No Data Leakage):** `TfidfVectorizer` được đóng gói bên trong `sklearn.pipeline.Pipeline` nên từ điển và trọng số IDF **chỉ được `fit` trên 4.459 mẫu train**, tuyệt đối không thấy tập test.
- **Lý do chọn F1 (spam) và PR-AUC thay vì Accuracy:** Vì `ham` chiếm ~86,6%, một mô hình ngây thơ luôn đoán `ham` đã đạt Accuracy 86,6% nhưng Recall spam = 0. F1 cân bằng giữa bắt đúng spam (Recall) và không chặn nhầm tin thật (Precision); PR-AUC đánh giá chất lượng xếp hạng xác suất trên lớp thiểu số độc lập với ngưỡng quyết định.

### 5.1.1 Đánh giá chất lượng dữ liệu (Data Quality Audit)
- **Độ sạch & tính nhất quán:** **0 dòng rỗng/null**, **0 xung đột nhãn**; từ vựng tập train có **7.756 từ**, tỷ lệ từ mới (OOV) trên tập test chỉ **5,88%**.
- **Trùng lặp dữ liệu & rò rỉ ngầm qua duplicate:** Có **403 dòng trùng nguyên văn (7,23%)** (`309 ham`, `94 spam`; còn **5.171 tin duy nhất**). Trong tập train (4.459 mẫu) có **3.658 ham duy nhất** và **539 spam duy nhất**. Trên split 80/20 `seed=42`, có **135/1.115 mẫu test (12,11%)** xuất hiện nguyên văn trong train — riêng lớp spam là **33/149 mẫu (22,15%)**, nên F1 chuẩn UCI có xu hướng lạc quan nhẹ so với spam hoàn toàn mới.
- **Độ phân tách đặc trưng rất mạnh (`ham` vs `spam`):**
  - Độ dài ký tự TB: `spam` **138,7** (trung vị 149) vs `ham` **71,5** (trung vị 52).
  - Tỷ lệ chữ số (`digit_ratio`): `spam` **11,65%** vs `ham` **0,42%** (gấp ~28 lần).
  - Tỷ lệ chữ hoa (`upper_ratio`): `spam` **11,09%** vs `ham` **5,85%**.
  - Chứa URL (`has_url`): `spam` **14,19%** vs `ham` **0,04%** (gấp >350 lần).
  - Từ khóa/tiền tệ quảng cáo (`£, $, €, free, win, prize, claim`): `spam` **61,71%** vs `ham` **3,09%**.
- **Nhiễu định dạng:** 309 dòng (5,5%) chứa HTML entities (`&lt;#&gt;`, `&amp;`), 483 dòng (8,7%) chứa ký tự non-ASCII (chủ yếu `£`).

### 5.2 Dữ liệu kiểm thử tự động (`tests/`)
- **`small_df` (fixture tổng hợp trong `tests/conftest.py`):** 100 mẫu (85 `ham`, 15 `spam` — tỷ lệ spam 15%), chứa từ khóa đặc trưng (`free`, `prize`, `call now`) và tin nhắn thường ngày. Giúp 40/41 unit & API test chạy trong **~1,5 giây** mà không phụ thuộc file UCI hay mạng.
- **Test dữ liệu thật (`@pytest.mark.slow`):** `test_load_real_data` kiểm tra đủ 5.574 dòng và tập nhãn `{"ham", "spam"}` trên `data/raw/SMSSpamCollection` (tự động skip có thông báo nếu máy chưa tải dữ liệu).
- **Test API cô lập:** Sử dụng `tmp_path` tạo `model.joblib` tạm thời từ `trained_pipeline` và `monkeypatch.setenv("MODEL_PATH", ...)` kèm `with TestClient(app)` để thực thi đúng vòng đời `lifespan`.

---

## 6. Mô Hình & Thông Số Cấu Hình (`conf/config.yaml`)

### 6.1 Trích xuất đặc trưng (TF-IDF — dùng chung)

| Tham số | Giá trị mặc định | Ý nghĩa |
|---|---|---|
| `features.max_features` | `5000` | Giới hạn 5.000 từ/cụm từ có tần suất cao nhất để giảm chiều và tránh overfit |
| `features.ngram_range` | `[1, 2]` | Kết hợp unigram (1 từ) và bigram (cụm 2 từ, ví dụ `"free entry"`, `"call now"`) |
| `features.lowercase` | `true` | Chuẩn hóa chữ thường |
| `features.sublinear_tf` | `true` | Dùng thang log `1 + log(tf)` để giảm ảnh hưởng của từ lặp quá nhiều trong 1 SMS |

### 6.2 Các mô hình phân loại & tham số chung

| Thành phần | Vai trò | Siêu tham số (`conf/config.yaml`) |
|---|---|---|
| **TF-IDF + Logistic Regression** (`logreg`) | **Baseline & mô hình phục vụ API** | `C = 10.0`, `max_iter = 1000`, `random_state = 42` |
| **TF-IDF + Multinomial Naive Bayes** (`naive_bayes`) | **Mô hình so sánh** | `alpha = 0.1` (Laplace/Lidstone smoothing) |
| **Tham số chung** | Kiểm soát tái lập & suy luận | `seed = 42`, `test_size = 0.2`, `threshold = 0.5`, `train.serve_model = logreg` |

---

## 7. Kết Quả Đạt Được

### 7.0 Nâng cấp v0.2.0 — Phân loại 3 lớp (`ham / spam / smishing`), Đa nguồn & Chia 3 tập `train / val / test`
*(Nguồn xác thực: `reports/cleaning_report.json`, `reports/metrics.json`, `reports/evaluation_report.md`, chạy lúc `2026-12-19T08:16:28+00:00`, `seed = 42`)*

- **Tự động nạp & Làm sạch đa nguồn (`data.py` → `preprocess.py`, SHA-256 `097f0b3bf817088f...`):**
  - Tổng đầu vào thô: **15.765 dòng** (UCI `SMSSpamCollection` 5.574 dòng + Mendeley `Dataset_10191.csv` 10.191 dòng có xác thực SHA-256 + tự động quét `data/incoming/*.{csv,tsv,jsonl}`).
  - Làm sạch & khử trùng lặp: loại **6.438 dòng trùng nguyên văn**, tinh chỉnh **196 dòng `uci:spam → mendeley:smishing`**, loại **232 dòng xung đột nhãn mơ hồ** → còn **9.095 tin duy nhất (0% overlap giữa train/val/test)**: `4.888 ham` (53,74%), `1.876 spam` (20,63%), `2.331 smishing` (25,63%).
  - Chia 3 tập stratified **70/15/15**: **Train 6.366** (`3.421 / 1.313 / 1.632`), **Val 1.364** (`733 / 282 / 349` — dùng chọn ngưỡng độc lập), **Test 1.365** (`734 / 281 / 350` — giữ kín hoàn toàn).
- **Tiền xử lý 2 tầng:** Tầng 1 làm sạch & khử trùng offline (`preprocess.py`); Tầng 2 nhúng `TextPreprocessor` (`__URL__`, `__EMAIL__`, `__PHONE__`, `__MONEY__`, `__NUM__`, `__PLACEHOLDER__`, HTML unescape, Unicode NFKC) trực tiếp trong `sklearn.Pipeline` (triệt tiêu *training–serving skew*).

| Mô hình (3 lớp — Test 1.365 mẫu) | **Macro-F1** | Weighted-F1 | Ham Specificity | Spam F1 | Smishing F1 | ROC-AUC (OvR) | PR-AUC (Macro) | Log Loss | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prep + TF-IDF + Logistic Regression** (`class_weight=balanced`) | **0.9647** | **0.9743** | **0.9959** | **0.9397** | **0.9598** | **0.9939** | **0.9846** | **0.0975** | **0.9744** |
| Prep + TF-IDF + Multinomial NB (`alpha=0.1`) | 0.9511 | 0.9648 | 0.9946 | 0.9181 | 0.9413 | 0.9896 | 0.9763 | 0.1580 | 0.9648 |

- **Chi tiết từng lớp & Ma trận nhầm lẫn 3×3 (`logreg` trên Test 1.365 mẫu, ngưỡng chọn trên `val` = `0.60`):**
  - `ham`: Precision `0.9932`, Recall `0.9959`, F1 **`0.9946`** (`731` đúng, chỉ `2` sang spam, `1` sang smishing).
  - `spam`: Precision `0.9364`, Recall `0.9431`, F1 **`0.9397`** (`265` đúng, `5` sót sang ham, `11` sang smishing).
  - `smishing`: Precision `0.9653`, Recall `0.9543`, F1 **`0.9598`** (`334` đúng, **`0` sót sang ham**, `16` sang spam).
- **Validation Threshold Sweep (`logreg` trên `val` 1.364 mẫu):** `0.30 → Macro-F1 0.9455 (Ham FP=12)`, `0.40 → 0.9469 (FP=9)`, `0.50 → 0.9476 (FP=8)`, **`0.60 → 0.9504 (Ham Spec 0.9959, FP=3, tự động chọn)`**.
- **Learning Curve 3 lớp (`logreg`):** `25% (1.591) → Macro-F1 0.9322`, `50% (3.183) → 0.9456`, `75% (4.774) → 0.9524`, `100% (6.366) → 0.9647` (`PR-AUC 0.9846`).
- **Kiểm chứng v0.2.0:** `ruff check .` & `ruff format --check .` PASS; `pre-commit run --all-files` 6/6 PASS; `docker compose config -q` PASS; **`pytest -v` 50 passed (2,35s)** (gồm `test_preprocess.py`, `POST /reload`, Promotion Gate `macro_f1` + sàn `min_ham_specificity`).

### 7.1 So sánh mô hình phiên bản 2 lớp trước đó (UCI 1.115 mẫu, seed = 42, threshold = 0.5 — tham chiếu lịch sử)
*(Nguồn xác thực: `reports/metrics.json` và `reports/evaluation_report.md`, chạy lúc `2026-12-18T04:34:08+00:00` sau bản hoàn thiện Mức 1)*

| Mô hình | Precision (spam) | Recall (spam) | **F1 (spam)** | Specificity (ham) | ROC-AUC | **PR-AUC** | Log Loss | Accuracy (tham khảo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TF-IDF + Logistic Regression** | **0.9926** | **0.8993** | **0.9437** | **0.9990** | **0.9922** | **0.9797** | **0.0530** | **0.9857** |
| TF-IDF + Multinomial NB | 0.9779 | 0.8926 | **0.9333** | 0.9969 | 0.9886 | 0.9712 | 0.0577 | 0.9830 |
| *Chênh lệch (LogReg − NB)* | *+0.0147* | *+0.0067* | *+0.0104* | *+0.0021* | *+0.0036* | *+0.0085* | *-0.0046* | *+0.0027* |

### 7.2 Phân tích Ma trận nhầm lẫn (Confusion Matrix)

| Mô hình | TN (`ham → ham`) | FP (`ham → spam`) | FN (`spam → ham`) | TP (`spam → spam`) | Tổng mẫu test |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | 965 | **1** | **15** | **134** | 1.115 |
| **Multinomial Naive Bayes** | 963 | 3 | 16 | 133 | 1.115 |

### 7.2.1 Phân tích Quét ngưỡng quyết định (`threshold_sweep` — Logistic Regression, test 1.115 mẫu)
*(Tính trực tiếp từ `y_proba` không cần train lại, xuất tự động trong `reports/evaluation_report.md`)*

| Ngưỡng `P(spam)` | Precision (spam) | Recall (spam) | **F1 (spam)** | FP (`ham → spam`) | FN (`spam → ham`) | Nhận định vận hành |
|---:|---:|---:|---:|---:|---:|---|
| **0.30** | 0.9720 | **0.9329** | **0.9521** | 4 | **10** | F1 cao nhất; giảm 33% spam bị bỏ sót (15 → 10), đổi lấy 4 FP |
| **0.40** | 0.9786 | 0.9195 | 0.9481 | 3 | 12 | Cân bằng tốt giữa Recall cao và FP thấp |
| **0.50** *(mặc định)* | 0.9926 | 0.8993 | 0.9437 | 1 | 15 | Mặc định an toàn, gần như không chặn nhầm tin thật |
| **0.60** | **1.0000** | 0.8859 | 0.9395 | **0** | 17 | Không có báo động giả (FP = 0), ưu tiên tuyệt đối không mất tin ham |

### 7.2.2 Đường cong học (Learning Curve — `logreg`, xuất tự động trong `reports/evaluation_report.md`)

| Tỷ lệ tập train | Số mẫu train | Số mẫu `spam` | Precision (spam) | Recall (spam) | **F1 (spam)** | **PR-AUC** |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 1.114 | 149 | 1.0000 | 0.8322 | **0.9084** | 0.9695 |
| 50% | 2.229 | 299 | 1.0000 | 0.8993 | **0.9470** | 0.9785 |
| 75% | 3.344 | 448 | 0.9926 | 0.8993 | **0.9437** | 0.9786 |
| **100%** | **4.459** | **598** | **0.9926** | **0.8993** | **0.9437** | **0.9797** |

> **Nhận xét cỡ mẫu:** Với mô hình tuyến tính TF-IDF + Logistic Regression trên bộ UCI, hiệu năng gần như **bão hòa từ mốc 50%–75% dữ liệu train** (`PR-AUC` chỉ nhích `+0.0012` khi tăng từ 2.229 lên 4.459 mẫu). Do đó 4.459 mẫu train là **đủ dùng cho mục tiêu MLOps trên CPU**, nhưng với chỉ **539 tin spam duy nhất** thì vẫn còn nhỏ nếu triển khai production đa ngữ hoặc huấn luyện Deep Learning.

### 7.3 Thử nghiệm thay đổi siêu tham số qua Hydra CLI & Promotion Gate
*(Xác nhận Promotion Gate chặn thành công mô hình hồi quy chất lượng)*

| Cấu hình | Mô hình | Precision (spam) | Recall (spam) | F1 (spam) | Accuracy | Quyết định Promotion Gate |
|---|---|---:|---:|---:|---:|---|
| Mặc định (`C=10.0`, `max_features=5000`) | `logreg` | 0.9926 | 0.8993 | **0.9437** | 0.9857 | **PROMOTED** (`models/model.joblib` & `production.json`) |
| Override (`C=1.0`, `max_features=3000`) | `logreg` | 1.0000 | 0.8188 | 0.9004 | 0.9758 | **REJECTED** (`delta = -0.0433 < 0.0` → giữ nguyên bản `0.9437`) |
| Mặc định (`alpha=0.1`, `max_features=5000`) | `naive_bayes` | 0.9779 | 0.8926 | 0.9333 | 0.9830 | *(mô hình so sánh)* |
| Override (`alpha=0.1`, `max_features=3000`) | `naive_bayes` | 0.9852 | 0.8926 | **0.9366** | 0.9839 | *(mô hình so sánh)* |

### 7.4 Kết quả kiểm thử kỹ thuật, API, Monitoring, Drift & Docker

| Hạng mục kiểm chứng | Lệnh thực thi | Trạng thái | Kết quả quan sát thực tế |
|---|---|---|---|
| Lint & Format | `ruff check .` & `ruff format --check .` | **PASS** | 0 lỗi, 16 file đúng chuẩn |
| Pre-commit hooks | `pre-commit run --all-files` | **PASS** | 6/6 hook pass (gồm `check-yaml` cho `ci.yaml`, `docker-compose.yml`, `dvc.yaml`, `monitoring/*.yml`) |
| Bộ test đầy đủ | `pytest -v` | **PASS** | **41 passed**, 0 failed trong 1.49s (gồm `test_registry_promote.py`, `test_drift.py`, `test_train.py`, `threshold_sweep`, `compute_learning_curve`, `/model`, `/metrics`, `/drift`, `/predict/batch`, test chống log raw SMS) |
| Docker Compose config | `docker compose config -q` | **PASS** | Hợp lệ (`api` + `prometheus` + `grafana`) |
| Promotion Gate thực tế | Train mặc định (`0.9437`) → Train override (`0.9004`) | **PASS** | Bản đầu `PROMOTED`, bản hồi quy `REJECTED (delta -0.0433)` và giữ nguyên `production.json` |
| Docker build | `docker build -t sms-spam-api .` | **PASS** | Build sạch trên `python:3.11-slim` kèm `prometheus-client` (`BUILD_EXIT=0`) |
| Container Level 2 smoke tests | `/health`, `/model`, `/predict`, `/predict/batch`, `/metrics`, `drift.py`, `/drift` | **PASS** | Tất cả 200 OK; `/model` trả đúng `production.json`; `/metrics` xuất đủ 5 metric Prometheus; `drift.py` chạy KS+Chi2 trên log ẩn danh (`n_reference=4459, n_current=4`) và `/drift` trả JSON live |
| Môi trường Conda & `dvc repro` | `conda env create` / `dvc repro` | **UNTESTED** | Máy phát triển chưa cài `conda` và `dvc` (đều là công cụ tùy chọn trên host) |
| GitHub Actions CI cho bản Mức 2 | Workflow `CI` (`test` + Compose + Job Summary → `docker`) | **PENDING** | Chạy tự động ngay sau khi push & mở PR `feat/cuong-env` → `main` |

---

## 8. Nhận Xét & Đánh Giá Chuyên Sâu

### 8.1 Điểm mạnh của kết quả
1. **Logistic Regression vượt trội toàn diện ở cấu hình mặc định:** `logreg` dẫn đầu trên **mọi chỉ số** (F1 `0.9437` vs `0.9333`, PR-AUC `0.9797` vs `0.9712`, ROC-AUC `0.9922` vs `0.9886`) và có **Log Loss thấp hơn** (`0.0530` vs `0.0577`), chứng tỏ xác suất dự đoán `P(spam)` được hiệu chỉnh (calibrated) tốt hơn Multinomial Naive Bayes. Việc chọn `logreg` làm `serve_model` là hoàn toàn có cơ sở định lượng.
2. **Tỷ lệ báo động giả (False Positive) cực thấp:** Với `Specificity = 0.9990`, Logistic Regression chỉ phân loại nhầm **1 / 966 tin nhắn hợp lệ** thành spam (`FP = 1`). Trong thực tế vận hành lọc SMS, đây là đặc tính rất quan trọng vì chặn nhầm tin nhắn quan trọng (OTP, ngân hàng, gia đình) gây trải nghiệm tệ hơn nhiều so với để lọt một tin quảng cáo.
3. **Độ nhạy với điều chuẩn (Regularization) giải thích rõ hiệu năng:** Khi giảm `C` từ `10.0` xuống `1.0` (tăng phạt L2), Logistic Regression trở nên quá bảo thủ: Precision lên `1.0` (`FP = 0`) nhưng Recall tụt mạnh từ `0.8993` xuống `0.8188` (bỏ sót 27 spam thay vì 15). Ngược lại, Naive Bayes lại tăng nhẹ F1 (`0.9333 → 0.9366`) khi giảm `max_features` xuống `3000` do giảm nhiễu từ các n-gram hiếm.
4. **Tính tái lập kỹ thuật cao:** Nhờ pin toàn bộ phiên bản thư viện, cố định `seed = 42` và nhúng TF-IDF trong `Pipeline`, kết quả huấn luyện giữa máy Windows (Python 3.12) và Docker Linux (Python 3.11) khớp hoàn toàn.

### 8.2 Hạn chế & Rủi ro đã nhận diện
1. **Recall spam còn dư địa cải thiện (`~89.9%`):** Ở ngưỡng mặc định `threshold = 0.5`, mô hình vẫn bỏ sót **15 / 149 tin spam** (`FN = 15`). Vì PR-AUC rất cao (`0.9797`), việc hạ nhẹ ngưỡng (ví dụ `0.35–0.40` qua validation/CV) có thể cải thiện đáng kể Recall mà vẫn giữ Precision cao.
2. **Dữ liệu nguồn cũ & đơn ngữ:** Bộ UCI SMS Spam Collection chủ yếu là tiếng Anh và thu thập từ lâu, chưa phản ánh spam hiện đại (link rút gọn mới, lừa đảo tiếng Việt/đa ngữ, ký tự biến thể lách bộ lọc).
3. **Độ phủ vòng đời MLOps đã đạt Mức 2 (CPU-only):** Dự án đã hoàn thiện trọn vòng đời Pipeline MLOps 6 giai đoạn gồm: reproducible training (Hydra + `dvc.yaml`), Model Registry + Promotion Gate chặn hồi quy, Threshold Sensitivity Sweep (`0.30` đạt F1 **0.9521**) + Learning Curve tự động, 41 unit/API test, Docker + Compose (`api` + `prometheus` + `grafana`), giám sát `/metrics` và phát hiện Data/Label Drift ẩn danh (`KS-test + Chi-square`).
4. **Hạng mục chưa chạy cục bộ:** `conda env create` và `dvc repro` (máy chưa cài `conda`/`dvc`), và quan sát live Grafana UI qua `docker compose up -d` (mới kiểm chứng `docker compose config -q` và container API `/metrics`).

---

## 9. Lịch Sử Cập Nhật Báo Cáo

| Ngày | Commit đối chiếu | Tóm tắt cập nhật |
|---|---|---|
| 2026-12-18 (01:12) | `fd97801` (`feat/huy-test-ci`) | Khởi tạo báo cáo tổng hợp đầu tiên đầy đủ kiến trúc, công nghệ, 8 metric đánh giá, confusion matrix, kết quả override Hydra, kiểm thử API/Docker và nhận xét chuyên sâu. |
| 2026-12-18 (11:40) | `feat/cuong-env` (`95e94f3`) | Hoàn thiện Mức 1 (`_append_history` + `test_train.py`, `latency_ms` & `/predict/batch`, CI Job Summary, `.env.example`, Mermaid tô màu); xác nhận 27/27 pytest, 6/6 pre-commit, Docker build + 6/6 container API smoke tests. |
| 2026-12-18 (12:00) | `feat/cuong-env` (`5d3aa8c`) | Hoàn thiện & đẩy lên `origin/feat/cuong-env` toàn bộ Mức 2 (Model Registry + Promotion Gate, Prometheus `/metrics` + `/model` + `/drift`, `monitoring/` + `docker-compose.yml`, KS/Chi-square Drift Detection ẩn danh, `threshold_sweep`, `dvc.yaml`); cập nhật sơ đồ Level 2, `README.md`, `presentation_script.md` và xác nhận 40/40 pytest + Docker live smoke test. |
| 2026-12-19 (13:14) | `feat/cuong-env` (uncommitted) | Tích hợp `compute_learning_curve` vào `evaluate.py` + `train.py` (tự động xuất bảng Learning Curve 25%/50%/75%/100% vào `reports/evaluation_report.md` & `metrics.json`), bổ sung đánh giá chất lượng dataset (403 duplicates, 22,15% spam overlap, độ phân tách đặc trưng), thêm `reports/test_plan.md` và xác nhận 41/41 pytest + 6/6 pre-commit pass. |
| 2026-12-19 (13:55) | `feat/cuong-env` (uncommitted) | Tái cấu trúc trọng tâm theo **Pipeline MLOps đầu-cuối (6 giai đoạn)**: bổ sung bảng đặc tả Stage Contract, 3 tuyến Pipeline cốt lõi, đồng bộ lại số liệu 41 tests và cập nhật đồng thời bản thảo cuối kỳ `reports/draft_v2/final_report.md` kèm hình vòng đời pipeline `09_mlops_pipeline_lifecycle.png`. |
| 2026-12-19 (15:20) | `feat/cuong-env` (uncommitted) | **Nâng cấp v0.2.0 (3 lớp `ham/spam/smishing`):** tích hợp đa nguồn tự động UCI + Mendeley `Dataset_10191.csv` (xác thực SHA-256) + `data/incoming/`, xây dựng `preprocess.py` 2 tầng (`clean_dataset` + `TextPreprocessor` trong `sklearn.Pipeline`), chia 3 tập `train/val/test` 70/15/15 (chọn ngưỡng trên `val` = `0.60`), nâng Promotion Gate (`macro_f1` + sàn `min_ham_specificity`), thêm `POST /reload`, cập nhật `dvc.yaml` 3 stage & `ci.yaml`; đạt **`Macro-F1 = 0.9647`**, **`Ham Specificity = 0.9959`**, **`Log Loss = 0.0975`**, **50/50 pytest PASS**. |
