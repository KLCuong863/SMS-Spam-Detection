# Báo Cáo Tổng Hợp Dự Án: SMS Spam & Smishing Detection – MLOps (IT5414)

> **Tài liệu sống (Living Report):** Báo cáo này tổng hợp toàn bộ kiến trúc, pipeline MLOps, công nghệ, dữ liệu đa nguồn, tiền xử lý 2 tầng, mô hình 3 lớp, kết quả thực nghiệm, kiểm thử và nhận xét kỹ thuật của dự án.
> **Quy tắc bảo trì:** Mọi thay đổi về source code, cấu hình (`conf/config.yaml`), bộ test, CI/Docker hoặc mỗi lần chạy lại huấn luyện (`python -m spam_detection.train`) đều **phải cập nhật lại báo cáo này** theo hướng dẫn trong [WORKLOG_TODO.md](../WORKLOG_TODO.md).

<<<<<<< HEAD
- **Cập nhật lần cuối:** 2026-12-26 (01:55 GMT+7)
- **Phạm vi hệ thống:** Phân loại **3 lớp** (`ham` / `spam` / `smishing`), đa nguồn tự động, tiền xử lý 2 tầng, chia 3 tập `train/val/test`, Promotion Gate đa tiêu chí, **`AutoDriftMonitor` tự động cập nhật**, **cô lập cụm container `sms_v2`** (`:8001/:19091/:3001`, `monitoring_v2/`), **triển khai Offline/LAN đã gia cố** (`model_transfer.py` + `docker-compose.offline.yml`) & **77 tests A→Z**
- **Nhánh đối chiếu:** `sms_v2` (đã merge `feat/huy-offline-model-transfer` tại `ac011e2`)
=======
- **Cập nhật lần cuối:** 2026-12-25
- **Phạm vi hệ thống:** Phân loại **3 lớp** (`ham` / `spam` / `smishing`), đa nguồn tự động, tiền xử lý 2 tầng, chia 3 tập `train/val/test`, Promotion Gate đa tiêu chí & `POST /reload`
- **Nhánh đối chiếu:** `feat/huy-offline-model-transfer`; các thay đổi cục bộ chưa commit đang cập nhật README, tài liệu LAN, scripts triển khai, Compose và change log.
>>>>>>> feat/huy-offline-model-transfer
- **Repository:** https://github.com/KLCuong863/SMS-Spam-Detection

---

## 1. Thông Tin Chung & Phân Công Nhóm

### 1.1 Mục tiêu dự án
Xây dựng một **pipeline MLOps đầu-cuối tự động, tái lập được và kiểm chứng được (MLOps Level 2 trên CPU)** cho bài toán phân loại tin nhắn SMS tiếng Anh thành **3 lớp** (`ham`, `spam`, `smishing`): từ tự động nạp dữ liệu đa nguồn (kèm SHA-256), làm sạch & tiền xử lý 2 tầng chống *training–serving skew*, chia 3 tập stratified `train/val/test`, huấn luyện & tự động chọn ngưỡng trên `val`, cổng kiểm duyệt chất lượng đa tiêu chí (Promotion Gate + Atomic Registry), 50 bài kiểm thử tự động, đóng gói Docker Compose (FastAPI + Prometheus + Grafana), nạp nóng `POST /reload`, phát hiện Data/Label Drift ẩn danh đến CI/CD 2 job trên GitHub Actions.

### 1.2 Thành viên và phạm vi phụ trách

| Họ tên | MSSV | Nhánh làm việc | Vai trò & File sở hữu chính |
|---|---|---|---|
| **Khổng Lê Cường** | 20260095E | `feat/cuong-env` | Thiết lập repository & môi trường (`environment.yaml`, `requirements.txt`, `pyproject.toml`, `.gitignore`, `.dockerignore`, `.pre-commit-config.yaml`, `CONTRIBUTING.md`, `AGENTS.md`), kiến trúc pipeline, tổng hợp `README.md` & báo cáo |
| **Ngô Việt Bắc** | 20260102E | `feat/bac-data-train` | Nạp đa nguồn & tiền xử lý (`data.py`, `preprocess.py`), mô hình & đánh giá 3 lớp (`model.py`, `evaluate.py`), huấn luyện Hydra (`train.py`, `conf/config.yaml`), Registry/Promotion Gate (`registry.py`, `promote.py`) |
| **Nguyễn Thế Anh** | 20260266E | `feat/anh-api-docker` | Serving FastAPI 3 lớp + `POST /reload` (`api.py`), `Dockerfile`, `docker-compose.yml`, Prometheus/Grafana (`monitoring/`) & kiểm thử container |
| **Hà Ngọc Huy** | 20260084E | `feat/huy-test-ci` | Bộ kiểm thử 50 tests (`tests/`), Drift Detection 3 lớp (`drift.py`), xuất báo cáo đánh giá tự động & CI 2-job (`.github/workflows/ci.yaml`) |

---

## 2. Lịch Sử Tiến Hóa Các Giai Đoạn Dự Án

| Giai đoạn / Nhánh | Mốc chính | Hạng mục đã hoàn thành | Trạng thái |
|---|---|---|---|
| **Khởi tạo v1 (`main`)** | `1ca3d9e`, `8596683` | Dựng cấu trúc `src`-layout, pipeline 2 lớp UCI ban đầu | Đã merge `origin/main` |
| **4 Nhánh Feature Nhóm** | `aff7043`, `b20679d`, `b61aaf0`, `73a9f90`, `fd97801` | Hoàn thiện môi trường, Hydra config, FastAPI `lifespan`, Dockerfile, CI 2-job, mở rộng metric xác suất & `evaluation_report.md` | Đã push & merge PR #1–#2 |
| **Hoàn thiện Mức 1 & Mức 2 (`v0.1.0`)** | `95e94f3`, `5d3aa8c`, `f9ee04b` | Sửa `_append_history` LF + `test_train.py`; thêm `/predict/batch`, `latency_ms`, CI Job Summary, Model Registry + Promotion Gate, Prometheus `/metrics`, Grafana dashboard, KS/Chi2 Drift ẩn danh, `dvc.yaml`, Learning Curve tự động (`41 tests`) | Đã push `origin/feat/cuong-env` |
| **Nâng cấp 3 lớp** | `81d223c` | Nâng cấp phân loại **3 lớp (`ham/spam/smishing`)**, đa nguồn UCI + Mendeley `Dataset_10191.csv` (SHA-256) + auto-ingest `data/incoming/`, xây dựng `preprocess.py` 2 tầng (`clean_dataset` + `TextPreprocessor` trong `sklearn.Pipeline`), chia 3 tập `70/15/15` (`0% overlap`), chọn ngưỡng trên `val` (`0.60`), Promotion Gate đa tiêu chí (`macro_f1` + `min_ham_specificity`), **`POST /reload`**, `dvc.yaml` 3 stage, Grafana Threat Ratio, **50/50 pytest & Docker smoke test PASS** | Đã kiểm chứng & push `origin/feat/cuong-env` |

---

## 3. Kiến Trúc Hệ Thống & Thiết Kế Pipeline MLOps Đầu-Cuối

### 3.1 Sơ đồ luồng Pipeline tổng thể & CI/CD

```mermaid
flowchart LR
    SRC[("Đa nguồn dữ liệu<br/>UCI 5.574 · Mendeley 10.191<br/>+ auto data/incoming/*")] --> DATA["[1] Data & Preprocess Pipeline<br/>data.py · preprocess.py<br/>SHA-256 · khử trùng -> 9.095<br/>chia 70/15/15 (0% overlap)"]
    CFG["Control Plane<br/>conf/config.yaml (Hydra)<br/>dvc.yaml (3 stage)"] --> TRAIN
    DATA --> TRAIN["[2] Train & Eval Pipeline (3 lớp)<br/>Pipeline(TextPreprocessor -> TF-IDF -> LogReg/NB)<br/>chọn ngưỡng trên Val (0.60)"]
    TRAIN --> EVAL["evaluate.py<br/>Macro-F1 · 3x3 CM · OvR ROC<br/>Val Sweep · Learning Curve"]
    EVAL --> REP["reports/<br/>cleaning_report · metrics.json<br/>evaluation_report.md · reference_features"]
    TRAIN --> PROMO{"[3] Promotion Gate đa tiêu chí<br/>macro_f1 >= prod &<br/>ham_specificity >= 0.95?"}
    PROMO -- "PASS (atomic os.replace)" --> ART[("registry/production.json<br/>models/model.joblib (461 KB)")]
    PROMO -- "REJECT (chặn hồi quy)" --> KEEP["Giữ bản production cũ"]
    ART -->|"lifespan + POST /reload"| API["[5] Serving Pipeline (api.py)<br/>/predict · /batch · /reload<br/>/model · /metrics · /drift"]
    API --> MON["[6] Monitoring Stack<br/>Prometheus :19091 -> Grafana :3001 (v2)"]
    API --> DRIFT["[6] Drift 3 lớp (drift.py)<br/>KS 2 mẫu + Chi2 trên logs ẩn danh"]
    DRIFT -. "Warning -> thả data vào incoming/ -> Retrain" .-> SRC
    CI["[4] CI/CD (.github/workflows/ci.yaml)"] -.-> |"Job 1: test (50 tests + summary) -> Job 2: docker (7 API smoke)"| API

    classDef data fill:#E3F2FD,stroke:#1565C0,color:#0D47A1
    classDef cfg fill:#FFFDE7,stroke:#F9A825,color:#5D4037
    classDef train fill:#F3E5F5,stroke:#6A1B9A,color:#4A148C
    classDef serve fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20
    classDef monitor fill:#FFF3E0,stroke:#E65100,color:#BF360C
    class SRC,DATA data
    class CFG,PROMO cfg
    class TRAIN,EVAL,REP,ART,KEEP train
    class API serve
    class MON,DRIFT,CI monitor
```

### 3.2 Đặc tả chi tiết 6 bước Pipeline MLOps (Stage Contract)

| Bước Pipeline | Entry Point / Module | Đầu vào chính | Tham số kiểm soát (`conf/config.yaml`) | Đầu ra & Artifact | Cổng kiểm chứng & Cơ chế an toàn |
|---|---|---|---|---|---|
| **[1] Data & Preprocess Pipeline** | `python -m spam_detection.data` · `python -m spam_detection.preprocess` (`dvc.yaml:download,preprocess`) | UCI `.zip`, Mendeley `.csv`, `data/incoming/*.{csv,tsv,jsonl}` | `data.sources.*`, `preprocess.*`, `val_size=0.15`, `test_size=0.15`, `seed=42` | `data/processed/{train,val,test}.csv`, `reports/cleaning_report.json`, SHA-256 fingerprint | Xác thực SHA-256; HTML/NFKC; khử 6.438 dòng trùng + tinh chỉnh 196 `uci:spam→smishing` + loại 232 xung đột; **0% overlap** giữa 3 tập (`test_data.py`, `test_preprocess.py`) |
| **[2] 3-Class Train & Eval Pipeline** | `python -m spam_detection.train` (`model.py`, `train.py`, `evaluate.py`, `dvc.yaml:train`) | `train.csv` (6.366), `val.csv` (1.364), `test.csv` (1.365) | `preprocess.*`, `features.*`, `models.*`, `train.auto_select_threshold`, `min_ham_specificity=0.98` | `models/candidates/<run_id>.{joblib,json}`, `reports/metrics.json`, `metrics_history.csv`, `evaluation_report.md`, `confusion_matrix_*.csv`, `reference_features.csv` | `TextPreprocessor` + `TfidfVectorizer` bọc trong `sklearn.Pipeline` (0% leakage & 0% train–serve skew); tự chọn ngưỡng trên **`val`** (`0.60`); `_append_history` chuẩn LF tự migrate schema |
| **[3] Promotion Gate đa tiêu chí** | `promote.py` (tự động cuối `train.py` hoặc CLI `python -m spam_detection.promote`) | Candidate `macro_f1` & `ham_specificity` vs `production.json` | `promote.metric=macro_f1`, `min_delta=0.0`, `min_ham_specificity=0.95`, `force=false` | `reports/promotions/<run_id>.json` (`PROMOTED` / `REJECTED`) | Chặn đồng thời hồi quy `macro_f1` **và** mọi ứng viên tụt `ham_specificity < 0.95` (`test_registry_promote.py`) |
| **[4] Atomic Model Registry** | `registry.py` | Candidate đã vượt Promotion Gate | `paths.models_dir`, `paths.model_file` | `models/model.joblib` (461,4 KB), `models/registry/production.json`, `history.jsonl` | Ghi & copy nguyên tử qua `tempfile` + `os.replace()`; rollback 1 lệnh CLI (`--run-id ... --force`) |
| **[5] Serving Pipeline & Hot-Reload** | `uvicorn spam_detection.api:app` (`api.py`, `Dockerfile`, `docker-compose.yml`) | `MODEL_PATH`, HTTP JSON (`text` / `texts`) | `MODEL_PATH`, `REQUEST_LOG_PATH`, `DRIFT_REPORT_PATH` | Phản hồi 3 lớp (`label`, `probabilities`, `confidence`, `threat_probability`, `latency_ms`), `POST /reload`, `/metrics` (5 series), `logs/requests.jsonl` ẩn danh | `lifespan` fail-fast (`RuntimeError`); nạp nóng không downtime qua `POST /reload`; Pydantic `422`; lỗi I/O log không làm sập request; **0% raw SMS** |
| **[6] Monitoring & Drift 3 lớp** | `python -m spam_detection.drift` (`drift.py`), `monitoring/` | `reports/reference_features.csv` + `logs/requests.jsonl` | `drift.window=500`, `p_value=0.05`, `share_threshold=0.5` | `reports/drift_latest.json`, `GET /drift`, gauge `sms_drift_detected` (0/1), dashboard 5 panel Grafana (Threat Ratio) | KS 2 mẫu (5 đặc trưng ẩn danh) + Chi-square 3 lớp (`ham/spam/smishing`); trả `insufficient_data` an toàn khi log rỗng |

### 3.3 Hợp đồng giao diện giữa các module (`src/spam_detection/`)

| Module | Hàm / Endpoint chính | Đầu vào → Đầu ra |
|---|---|---|
| `__init__.py` | `LABELS`, `HAM_LABEL`, `THREAT_LABELS`, `__version__` | `LABELS = ("ham", "spam", "smishing")`, `__version__ = "0.2.0"` |
| `data.py` | `download`, `download_mendeley`, `load_incoming`, `load_all_sources`, `split_train_val_test` | Tải UCI + Mendeley (SHA-256) + auto-scan `data/incoming/*` → `(combined_df, manifest)` → `(train_df, val_df, test_df)` stratified 70/15/15 |
| `preprocess.py` | `TextPreprocessor`, `clean_dataset`, `run_preprocess` | Làm sạch offline (`cleaning_report.json`, 0% overlap) + `sklearn` Transformer chuẩn hóa `__URL__`, `__EMAIL__`, `__PHONE__`, `__MONEY__`, `__NUM__`, `__PLACEHOLDER__` |
| `model.py` | `build_pipeline(name, cfg)` | `name ∈ {"logreg", "naive_bayes"}` → `Pipeline([("prep", TextPreprocessor), ("tfidf", TfidfVectorizer), ("clf", ...)])` |
| `evaluate.py` | `predict_proba_matrix`, `predict_with_threshold`, `evaluate`, `select_best_threshold`, `threshold_sweep`, `compute_learning_curve`, `save_evaluation_report` | Đánh giá 3 lớp 11 trường (`macro_f1`, `weighted_f1`, `ham_specificity`, `per_class`, `roc_auc_ovr`, `pr_auc_macro`, `log_loss`, 3×3 CM), chọn ngưỡng trên `val`, Learning Curve & xuất Markdown |
| `registry.py` / `promote.py` | `get_production`, `set_production`, `evaluate_and_promote` | Atomic file registry (`os.replace`, `production.json`, `history.jsonl`) & Promotion Gate đa tiêu chí (`macro_f1` + `min_ham_specificity`) |
| `drift.py` | `extract_text_features`, `detect_feature_drift`, `detect_label_shift`, `run_drift_check` | KS 2 mẫu trên 5 đặc trưng ẩn danh + Chi-square 3 lớp → `reports/drift_latest.json` |
| `train.py` | `@hydra.main(config_path="../../conf", config_name="config")` | Tự động chạy `run_preprocess` → train 2 model → chọn ngưỡng trên `val` → đánh giá `test` → Learning Curve → Promotion Gate → xuất `metrics.json` & `evaluation_report.md` |
| `api.py` | `GET /health`, `/model`, `/metrics`, `/drift`; `POST /predict`, `/predict/batch`, `/reload` | Phục vụ 3 lớp (`ham/spam/smishing`), hot-reload không downtime, Prometheus `/metrics`, log ẩn danh (0% raw SMS) |
| `model_transfer.py` | `export_model_bundle`, `install_model_bundle`; CLI `export` / `install` | Đóng gói `model.joblib` cùng manifest SHA-256; xác minh kích thước/hash và thay file đích nguyên tử trên máy offline |

### 3.4 Chuyển model và image tới máy không có Internet

Luồng TAR đã được thay bằng Docker Registry HTTP và HTTP file server trong LAN. `scripts/start_lan_registry.sh` khởi chạy registry trên cổng `1111` và lưu dữ liệu trong named volume. `scripts/export_offline_deployment.sh` yêu cầu `REGISTRY_HOST`, build/push API cho các nền tảng mặc định `linux/amd64,linux/arm64`, mirror Prometheus/Grafana theo từng nền tảng rồi tạo manifest đa kiến trúc; đồng thời xuất `deployment-assets.tar.gz` chỉ gồm model ZIP và cấu hình. `scripts/serve_lan_deployment.sh` phục vụ gói assets và installer trên cổng `2222`. B tải installer bằng `curl`; installer tự tải và giải nén model/config, pull ba image từ registry, xác minh/cài model, rồi khởi chạy API/Prometheus/Grafana. Máy B cần LAN tới A, Docker Engine + Compose v2, curl và cấu hình Docker cho phép HTTP registry. Grafana tắt plugin preinstall và kiểm tra cập nhật qua mạng.

HTTP không mã hóa lưu lượng; cấu hình mẫu chỉ phù hợp với LAN được tin cậy và không có xác thực registry. Docker daemon trên máy registry, máy build và máy deploy cần khai báo registry trong `insecure-registries`; BuildKit builder được cấu hình riêng trong script. Luồng đã được cập nhật trong mã và tài liệu, nhưng build/push qua registry HTTP và lựa chọn image đa kiến trúc chưa được kiểm chứng trên registry/máy thứ hai.

Việc kiểm tra SHA-256 phát hiện file bị hỏng hoặc thay đổi ngoài ý muốn trong lúc chuyển; nó không xác thực danh tính người tạo bundle. Gói model cần được lấy từ nguồn tin cậy và chuyển theo quy trình nội bộ đã được duyệt. Docker image cùng các Python dependencies phải được chuẩn bị sẵn trên máy offline.

---

## 4. Công Nghệ, Framework & Phiên Bản Sử Dụng

| Nhóm | Công nghệ / Thư viện | Phiên bản (Pinned) | Vai trò cụ thể |
|---|---|---|---|
| **Ngôn ngữ & Môi trường** | Python / conda / venv | Python 3.11 (target: `environment.yaml`, Docker, CI); Python 3.12.2 (local `.venv`) | Cô lập môi trường chạy thuần CPU |
| **Xử lý dữ liệu & ML** | `numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib` | `1.26.4`, `2.2.3`, `1.14.1`, `1.5.2`, `1.4.2` | Đọc đa nguồn, `TextPreprocessor`, TF-IDF, huấn luyện 3 lớp, KS/Chi-square drift, lưu/nạp artifact |
| **Quản lý cấu hình** | `hydra-core`, `omegaconf` | `1.3.2`, `2.3.0` | Tách toàn bộ tham số ra `conf/config.yaml`, hỗ trợ CLI override và snapshot trong `outputs/` |
| **Phục vụ & Giám sát** | `fastapi`, `pydantic`, `uvicorn`, `prometheus-client` | `0.115.6`, `2.10.4`, `0.32.1`, `0.21.1` | REST API 9 endpoint (OpenAPI `/docs`), validation 422, `lifespan` + `POST /reload` + `AutoDriftMonitor`, `/metrics` (14+ series) Prometheus + Grafana 11 panel & Alerting |
| **Kiểm thử & Chất lượng code** | `pytest`, `httpx`, `ruff`, `pre-commit` | `8.3.4`, `0.28.1`, `0.8.4`, `4.0.1` | **77 bài kiểm thử A→Z (11 file)**, lint/format chuẩn PEP8 (line-length 100), 6 hook tự động trước commit |
| **Đóng gói, Pipeline & CI/CD** | Docker (`python:3.11-slim`), Docker Compose, `dvc.yaml`, GitHub Actions | Docker 28.3.0, Prometheus v2.55.1, Grafana 11.3.0 | Layer cache, `docker-compose.yml` (API+Prometheus+Grafana), `dvc.yaml` 3 stage, CI 2 job (`test` + Job Summary → `docker` 7 API smoke) |
| **Theo dõi thực nghiệm** | File JSON/CSV/MD + Weights & Biases (tùy chọn) | `wandb==0.19.1` (optional) | Mặc định ghi `reports/`; bật `wandb.enabled=true` mà thiếu key sẽ cảnh báo và tiếp tục an toàn |

---

## 5. Dữ Liệu Đa Nguồn, Tiền Xử Lý & Dữ Liệu Kiểm Thử

### 5.1 Bộ dữ liệu thực tế hợp nhất (`reports/cleaning_report.json`)
- **Nguồn 1 — UCI SMS Spam Collection:** `data/raw/SMSSpamCollection` (**5.574 dòng**: `4.827 ham`, `747 spam`), SHA-256 `7d039a24a608...`.
- **Nguồn 2 — Mendeley Balanced Spam & Smishing Dataset (DOI `10.17632/vmg875v4xs.1`, CC BY 4.0):** `data/raw/Dataset_10191.csv` (**10.191 dòng**: `3.397 ham`, `3.397 spam`, `3.397 smishing`), xác thực tự động SHA-256 `68f464b4276d...`.
- **Nguồn 3 — Auto-Ingest (`data/incoming/*.{csv,tsv,jsonl}`):** tự động phát hiện và hợp nhất mọi dữ liệu mới thả vào thư mục.
- **Kết quả làm sạch Tầng 1 (`clean_dataset`):**
  - Tổng thô: **15.765 dòng** → loại **6.438 dòng trùng nguyên văn**, tinh chỉnh **196 dòng `uci:spam → mendeley:smishing`**, loại **232 dòng xung đột nhãn mơ hồ** → **9.095 tin duy nhất** (`7.376` Mendeley + `1.719` UCI; Fingerprint SHA-256 `097f0b3bf817088f...`):
    - `ham`: **4.888** (**53,74%**) — độ dài trung vị 53 ký tự, `has_phone = 0,16%`, `has_url = 0,04%`.
    - `spam`: **1.876** (**20,63%**) — độ dài trung vị 147 ký tự, `has_phone = 69,99%`, `has_url = 13,38%`.
    - `smishing`: **2.331** (**25,63%**) — độ dài trung vị 150 ký tự, **`has_phone = 87,34%`**, `has_url = 14,63%`.
- **Chia 3 tập Stratified 70/15/15 (`seed = 42`, kiểm chứng `0% overlap` giữa cả 3 cặp tập):**
  - **Train (70%):** **6.366 mẫu** (`3.421 ham` / `1.313 spam` / `1.632 smishing`)
  - **Val (15%):** **1.364 mẫu** (`733 ham` / `282 spam` / `349 smishing` — chọn ngưỡng độc lập)
  - **Test (15%):** **1.365 mẫu** (`734 ham` / `281 spam` / `350 smishing` — giữ kín hoàn toàn)

### 5.2 Dữ liệu kiểm thử tự động (`tests/`)
- **`small_df` (`tests/conftest.py`):** 120 mẫu tổng hợp 3 lớp (`60 ham`, `30 spam`, `30 smishing`), giúp **75/77 test nhanh** chạy hoàn toàn offline trong **~2,8 giây**.
- **Test dữ liệu thật (`@pytest.mark.slow`):** `test_load_real_uci_data` (5.574 dòng) và `test_load_real_mendeley_data` (10.191 dòng, đủ 3 lớp) tự skip nếu chưa tải file.
- **Test API & Preprocess cô lập:** dùng `tmp_path` + `monkeypatch` + `with TestClient(app)` kiểm thử đầy đủ `lifespan`, `POST /reload`, auto-ingest `data/incoming/`, và bảo mật log 0% raw SMS.

---

## 6. Mô Hình & Thông Số Cấu Hình (`conf/config.yaml`)

| Thành phần | Vai trò | Siêu tham số chính (`conf/config.yaml`) |
|---|---|---|
| **Tiền xử lý online (`TextPreprocessor`)** | Bước 1 trong `sklearn.Pipeline` | `unescape_html`, `normalize_unicode`, `replace_url`, `replace_email`, `replace_phone`, `replace_money`, `replace_numbers`, `replace_placeholders` = `true` |
| **Trích xuất đặc trưng (`TfidfVectorizer`)** | Bước 2 trong `sklearn.Pipeline` | `max_features = 8000`, `ngram_range = [1, 2]`, `lowercase = true`, `sublinear_tf = true` |
| **Logistic Regression (`logreg`)** | **Champion (phục vụ API)** | `C = 10.0`, `max_iter = 1000`, `class_weight = balanced`, `random_state = 42` |
| **Multinomial Naive Bayes (`naive_bayes`)** | **Mô hình đối chứng** | `alpha = 0.1` |
| **Chọn ngưỡng & Promotion Gate** | Kiểm soát rủi ro & chất lượng | `auto_select_threshold = true`, `min_ham_specificity = 0.98` (trên `val`) → chọn `0.60`; Promotion Gate: `metric = macro_f1`, `min_delta = 0.0`, `min_ham_specificity = 0.95` |

---

## 7. Kết Quả Đạt Được (3 lớp)

### 7.1 So sánh 2 mô hình trên tập Test kín (1.365 mẫu, `seed = 42`, ngưỡng chọn trên `val` = `0.60`)
*(Nguồn xác thực: `reports/metrics.json` và `reports/evaluation_report.md`, chạy lúc `2026-12-19T08:16:28+00:00`)*

| Mô hình | **Macro-F1** | Weighted-F1 | Ham Specificity | Spam F1 | Smishing F1 | ROC-AUC (OvR) | **PR-AUC (Macro)** | Log Loss | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prep + TF-IDF + Logistic Regression** | **0.9647** | **0.9743** | **0.9959** | **0.9397** | **0.9598** | **0.9939** | **0.9846** | **0.0975** | **0.9744** |
| Prep + TF-IDF + Multinomial NB | 0.9511 | 0.9648 | 0.9946 | 0.9181 | 0.9413 | 0.9896 | 0.9763 | 0.1580 | 0.9648 |
| *Chênh lệch (LogReg − NB)* | *+0.0136* | *+0.0095* | *+0.0013* | *+0.0216* | *+0.0185* | *+0.0043* | *+0.0083* | *-0.0605* | *+0.0096* |

### 7.2 Chi tiết từng lớp & Ma trận nhầm lẫn 3×3 (`logreg` trên Test 1.365 mẫu)

| Lớp | Precision | Recall | **F1** | Support | Dự đoán `ham` | Dự đoán `spam` | Dự đoán `smishing` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ham`** | 0.9932 | **0.9959** | **0.9946** | 734 | **731** | 2 | 1 |
| **`spam`** | 0.9364 | 0.9431 | **0.9397** | 281 | 5 | **265** | 11 |
| **`smishing`** | 0.9653 | 0.9543 | **0.9598** | 350 | **0** | 16 | **334** |

### 7.3 Quét & tự động chọn ngưỡng trên tập Validation (`val` 1.364 mẫu)

| Ngưỡng đe dọa `P(spam)+P(smishing)` | **Macro-F1** | Ham Specificity | Spam F1 | Smishing F1 | Ham FP | Threat FN | Nhận định |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.30 | 0.9455 | 0.9836 | 0.9097 | 0.9364 | 12 | 2 | Nhạy cao, nhiều FP hơn |
| 0.40 | 0.9469 | 0.9877 | 0.9127 | 0.9364 | 9 | 3 | Cân bằng trung bình |
| 0.50 | 0.9476 | 0.9891 | 0.9127 | 0.9377 | 8 | 3 | Mốc mặc định |
| **0.60** *(tự chọn trên `val`)* | **0.9504** | **0.9959** | **0.9156** | **0.9403** | **3** | **4** | **Tối ưu đồng thời cả Macro-F1 và Ham Specificity** |

### 7.4 Đường cong học 3 lớp (`compute_learning_curve` — `logreg`)

| Tỷ lệ tập train | Số mẫu train | Số `spam` | Số `smishing` | **Macro-F1** | Ham Specificity | **PR-AUC (Macro)** |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 1.591 | 328 | 408 | 0.9322 | 0.9932 | 0.9538 |
| 50% | 3.183 | 657 | 816 | 0.9456 | 0.9932 | 0.9660 |
| 75% | 4.774 | 985 | 1.224 | 0.9524 | 0.9959 | 0.9757 |
| **100%** | **6.366** | **1.313** | **1.632** | **0.9647** | **0.9959** | **0.9846** |

### 7.5 Benchmark Serving & Kết quả Kiểm thử Kỹ thuật

| Hạng mục kiểm chứng | Lệnh / Kịch bản | Trạng thái | Kết quả quan sát thực tế |
|---|---|---|---|
| **Lint & Pre-commit** | `ruff check .`, `ruff format --check .`, `pre-commit run --all-files` | **PASS** | 0 lỗi, 25 file Python đúng chuẩn, 6/6 hook pass |
| **Bộ test tự động A→Z** | `pytest -v` | **PASS** | **77 passed** (~3,1s), gồm `test_model_transfer.py` (15), `test_e2e_v2.py` (5), `test_drift_monitor.py` (2), `test_retrain_watcher.py` (2), `test_api.py` (22) |
| **Chống rò rỉ 3 tập** | Kiểm tra `data/processed/{train,val,test}.csv` | **PASS** | `6.366 / 1.364 / 1.365` — **overlap = 0 / 0 / 0** |
| **Serving Benchmark (`461,4 KB`)** | Online `/predict` vs Batch 10 vs Batch 50 | **PASS** | Online p50 **3,56 ms** (~242 tin/s); Batch 10 p50 **5,72 ms** (~1.553 tin/s); Batch 50 p50 **16,58 ms** (~2.655 tin/s, ~11×) |
| **Promotion Gate đa tiêu chí** | Baseline vs giảm `macro_f1` vs tụt `ham_specificity` (`0.90 < 0.95`) | **PASS** | Baseline **PROMOTED**; cả 2 ứng viên kém đều **REJECTED** |
| **Docker Build & 9 Endpoint (`v2` & `v1`)** | `docker compose config -q`, `docker build`, container live (`sms-spam-v2` trên `:8001/:19091/:3001` song song v1 `:8000/:19090/:3000`) | **PASS** | 6 container v1 & v2 chạy song song không xung đột; v2 auto-drift tự chuyển `drift_detected=True` (`trigger=request_count`, `drift_share=1.0`, `n_current=55`) và tự hồi phục `False` sau 575 tin thực tế, Prometheus v2 target `UP`, Grafana `:3001` `ok`, v1 giữ nguyên `drift_detected=False`; **0% raw SMS trong log** |
| **Drift Detection 3 lớp** | `run_drift_check()` trên Test thường vs Smishing Surge | **PASS** | Test thường: `drift_detected=False` (`p=0,999`); Surge: `drift_detected=True` (5/5 feature, Chi2 `p<0,0001`) |
| **Conda & `dvc repro` & Grafana UI** | `conda env create`, `dvc repro`, mở UI `:3000` | **UNTESTED** | Host chưa cài `conda`/`dvc`; chưa mở giao diện web Grafana trực tiếp |
| **LAN installer preflight & readiness** | `bash -n` trên 4 script; `docker compose ... config -q`; kiểm tra hai máy | **PARTIAL** | Shell syntax và Compose config pass; installer nay kiểm tra registry trước khi pull và chỉ báo thành công sau khi API/Prometheus/Grafana trả health trong tối đa 90 giây. Push/pull thật và triển khai hai máy vẫn chưa chạy trên host LAN. |

*(Tham chiếu lịch sử phiên bản 2 lớp `v0.1.0` trên UCI 5.574 mẫu: `logreg` đạt `F1 = 0.9437`, `Specificity = 0.9990`, `PR-AUC = 0.9797`, `Log Loss = 0.0530`, `CM = [[965, 1], [15, 134]]`.)*

---

## 8. Nhận Xét & Đánh Giá Chuyên Sâu

### 8.1 Điểm mạnh nổi bật của hệ thống
1. **Bảo vệ an toàn tối đa cho cả 2 mục tiêu đối nghịch:** Logistic Regression (`class_weight="balanced"`, ngưỡng chọn trên `val = 0.60`) vừa giữ **Ham Specificity = 99,59%** (chỉ chặn nhầm 3/734 tin bình thường), vừa đạt **0% tin `smishing` lọt sang `ham`** (334/350 đúng lớp `smishing`, 16 tin còn lại đều vẫn bị chặn dưới nhãn `spam`).
2. **Tiền xử lý 2 tầng giải quyết triệt để rò rỉ & train–serve skew:** Khử sạch 6.438 dòng trùng lặp (overlap 3 tập giảm từ 22,15% ở bản cũ về **0%**), tinh chỉnh thông minh 196 nhãn `uci:spam → smishing`, đồng thời đóng gói `TextPreprocessor` vào `sklearn.Pipeline` giúp chuẩn hóa thực thể (`__PHONE__`, `__URL__`, `__MONEY__`) khớp 100% lúc inference.
3. **Vận hành khép kín & linh hoạt:** Thả file dữ liệu mới vào `data/incoming/` → chạy `train.py` → Promotion Gate đa tiêu chí thẩm định → gọi `POST /reload` nạp nóng không cần restart container.

### 8.2 Hạn chế & Hướng mở rộng
1. **Dữ liệu tăng cường & ngôn ngữ:** Dữ liệu vẫn là tiếng Anh và một phần mẫu Mendeley có dạng thay từ đồng nghĩa (near-duplicate); cần tiếp tục bổ sung SMS tiếng Việt/đa ngữ thực tế qua `data/incoming/`.
2. **Cảnh báo chủ động & DVC lock:** Đã bổ sung cảnh báo Grafana `monitoring_v2/grafana/provisioning/alerting/alerts.yml` trên nhánh `sms_v2`; chưa sinh `dvc.lock` (`dvc repro`) và chưa test thực tế push/pull trên 2 máy LAN vật lý. Xem thêm tài liệu thiết kế Online → Offline Failover tại [docs/ONLINE_OFFLINE_FAILOVER_DESIGN.md](../docs/ONLINE_OFFLINE_FAILOVER_DESIGN.md) và kịch bản thuyết trình `v2` tại [reports/presentation_script_v2.md](presentation_script_v2.md).

---

## 9. Lịch Sử Cập Nhật Báo Cáo

| Ngày | Commit đối chiếu | Tóm tắt cập nhật |
|---|---|---|
| 2026-12-18 (01:12) | `fd97801` (`feat/huy-test-ci`) | Khởi tạo báo cáo tổng hợp đầu tiên đầy đủ kiến trúc, công nghệ, 8 metric đánh giá, confusion matrix, thử nghiệm Hydra và kiểm thử API/Docker. |
| 2026-12-18 (11:40) | `95e94f3` (`feat/cuong-env`) | Hoàn thiện Mức 1 (`_append_history` LF + `test_train.py`, `latency_ms` & `/predict/batch`, CI Job Summary, `.env.example`, Mermaid tô màu; 27/27 pytest). |
| 2026-12-18 (12:00) | `5d3aa8c` (`feat/cuong-env`) | Hoàn thiện Mức 2 – MLOps Level 2 trên CPU (Model Registry + Promotion Gate, Prometheus `/metrics`, Grafana dashboard, KS/Chi2 Drift ẩn danh, `threshold_sweep`, `dvc.yaml`; 40/40 pytest). |
| 2026-12-19 (13:55) | `f9ee04b` (`feat/cuong-env`) | Tích hợp Learning Curve tự động, đánh giá chất lượng dataset, đặc tả Pipeline 6 giai đoạn (41/41 pytest), gỡ theo dõi `works/`. |
| 2026-12-19 (19:10) | `81d223c` (`feat/cuong-env`) | **Đồng bộ toàn diện lên phân loại 3 lớp (`ham/spam/smishing`):** đa nguồn UCI + Mendeley (SHA-256) + `data/incoming/`, tiền xử lý 2 tầng `preprocess.py`, chia 3 tập `70/15/15` (0% overlap), chọn ngưỡng trên `val` (`0.60`), Promotion Gate đa tiêu chí, `POST /reload`, `dvc.yaml` 3 stage, **`Macro-F1 = 0.9647`**, **`Ham Specificity = 0.9959`**, **`Log Loss = 0.0975`**, **50/50 pytest & Docker 7 endpoint PASS**. |
| 2026-12-19 (22:45) | `feat/cuong-env` | **Nâng cấp `final_reports/` đạt chuẩn báo cáo MLOps HUST & cập nhật `presentation_script.md`:** đo thực tế độ phủ mã `78,1%` (`sys.monitoring`, `api.py 98,4%`, `preprocess.py 96,5%`, `evaluate.py 95,0%`), bổ sung công thức + bảng 5 đặc trưng KS-Test/Chi-square, mục 5 Sự cố Vận hành Thật, đánh giá Google Cloud MLOps Maturity (~Level 1.8), Runbook, tài liệu tham khảo (Sculley 2015, Google Cloud 2023) và Phụ lục checklist file demo. |
| 2026-12-20 (01:25) | `feat/cuong-env` | **Sửa URL tải Mendeley cho CI & chuẩn hóa `README.md`:** chuyển URL tải `Dataset_10191.csv` trong `conf/config.yaml` & `src/spam_detection/data.py` sang URL S3 công khai chính thức của Mendeley (giữ nguyên xác thực SHA-256 `68f464b4...`) để tránh cổng web `data.mendeley.com` chặn IP GitHub Actions; đồng thời viết lại `README.md` theo bố cục 8 mục chuẩn HUST MLOps. |
| 2026-12-24 | `feat/huy-offline-model-transfer` | Thêm CLI export/install model và luồng TAR full stack đã được smoke test trước đó. |
| 2026-12-25 | `feat/huy-offline-model-transfer` | Đổi gói image sang Docker Registry HTTP trong LAN; thêm HTTP file server để B tự tải model/config/installer, Buildx publish/mirror đa kiến trúc; chuẩn hóa cổng `1111`/`2222`; report và README cập nhật. Chưa xác minh giao tiếp thật trên hai máy. |
| 2026-12-25 (18:45) | `sms_v2` (`153d453`) | **Xây dựng hệ thống Drift Tự Động Cập Nhật & Cô lập Hoàn Toàn Cụm Container `sms_v2`:** nâng cấp `drift.py` (ghi nguyên tử `os.replace`, `min_samples=30`, `drift_history.jsonl`, `trim_request_log`, CLI `--watch`), thêm `drift_monitor.py` (`AutoDriftMonitor` dual-trigger `every_n_requests=50` + `interval=60s` + cooldown + no-op skip), tích hợp vào `api.py` (9 endpoints gồm `POST /drift/check` & `GET /drift/history`, 10+ Prometheus drift gauges), tách riêng `monitoring_v2/` (Grafana 11 panel + `alerts.yml`, giữ nguyên `monitoring/` của v1), thêm hook `train.reload_api_url` & `retrain_watcher.py`, cô lập Docker Compose `name: sms-spam-v2` / 3 container `sms-spam-v2-{api,prometheus,grafana}` / image `sms-spam-api:v2` / port `8001`/`19091`/`3001` (tránh dải port loại trừ `9081-9180` của Windows); xác thực **57/57 pytest, ruff & `docker compose config` PASS**. |
| 2026-12-26 (01:55) | `sms_v2` (sau `ac011e2`) | **Merge `feat/huy-offline-model-transfer` vào `sms_v2`, gia cố Offline, xây bộ test A→Z (77 tests) & sinh trọn bộ tài liệu `docs/`:** tắt auto-drift/log trên `docker-compose.offline.yml`, tham số hóa cổng (`PROMETHEUS_PORT=19090`), thêm `.gitattributes` LF cho `*.sh`, thêm `--expected-sha256` & chặn Zip Bomb giữa stream trong `model_transfer.py`, thêm `tests/test_model_transfer.py` (15) & `tests/test_e2e_v2.py` (5) đạt **77/77 pytest PASS**, sinh `docs/SYSTEM_ARCHITECTURE_V2.md`, `docs/CHANGELOG_V1_TO_V2.md`, `docs/lan-deployment-guide.md`, `docs/ONLINE_OFFLINE_FAILOVER_DESIGN.md`. |
