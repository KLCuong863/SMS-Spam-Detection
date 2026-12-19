# Chuyên đề 3: Kiến trúc Hệ thống & Thiết kế Pipeline MLOps Đầu-Cuối

> Tài liệu đặc tả toàn bộ kiến trúc 10 thành phần, luồng Pipeline 6 bước khép kín, Stage Contract, hợp đồng giao diện 9 module, bảng Quyết định kỹ thuật (Decision Log), Ma trận 10 Failure Modes và luồng tương tác thời gian thực của hệ thống `SMS-Spam-Detection v0.2.0`.

---

## 1. Vòng đời Pipeline MLOps 6 bước Khép kín

![Vòng đời Pipeline MLOps 6 bước v0.2.0](figures/09_mlops_pipeline_lifecycle.png)

*Hình 3.1: Luồng vận hành chính đọc từ trái sang phải qua 6 bước (1 → 6) với hình thoi Promotion Gate đa tiêu chí và vòng phản hồi khép kín qua `data/incoming/` + `POST /reload`, hậu thuẫn bởi 2 lớp nền tảng (Tái lập/Phiên bản và CI/CD 2 Job).*

### Bảng Đặc tả 6 bước Pipeline (End-to-End Stage Contract)

| Bước | Entry Point / Module | Đầu vào | Tham số kiểm soát (`conf/config.yaml`) | Đầu ra / Artifact | Cổng kiểm chứng (Gate) |
|---|---|---|---|---|---|
| **[1] Nạp & Làm sạch** | `python -m spam_detection.data` · `python -m spam_detection.preprocess` | UCI `.zip`, Mendeley `.csv`, `data/incoming/*` | `data.sources.*`, `preprocess.*`, `val_size=0.15`, `test_size=0.15`, `seed=42` | `data/processed/{train,val,test}.csv`, `reports/cleaning_report.json`, SHA-256 manifest | Xác thực SHA-256; 11 test (`test_data.py` + `test_preprocess.py`); **0% overlap** giữa 3 tập |
| **[2] Huấn luyện 3 lớp** | `python -m spam_detection.train` (`model.py`, `evaluate.py`, `train.py`) | `train.csv` (6.366), `val.csv` (1.364), `test.csv` (1.365) | `preprocess.*`, `features.*`, `models.*`, `train.auto_select_threshold`, `min_ham_specificity=0.98` | `candidates/<run_id>.{joblib,json}`, `metrics.json`, `evaluation_report.md`, `reference_features.csv` | `TextPreprocessor` + `TF-IDF` trong `sklearn.Pipeline`; chọn ngưỡng trên `val` (`0.60`); 10 test (`test_model.py` + `test_train.py`) |
| **[3] Promotion Gate** | `promote.py` (tự động cuối `train.py` hoặc CLI) | Candidate `macro_f1` & `ham_specificity` vs `production.json` | `promote.metric=macro_f1`, `min_delta=0.0`, `min_ham_specificity=0.95`, `force=false` | `reports/promotions/<run_id>.json` (`PROMOTED` / `REJECTED`) | Chặn đồng thời hồi quy `macro_f1` **và** tụt `ham_specificity < 0.95` (`test_registry_promote.py`) |
| **[4] Atomic Registry** | `registry.py` | Candidate đã duyệt | `paths.models_dir`, `paths.model_file` | `models/model.joblib` (461,4 KB), `models/registry/production.json`, `history.jsonl` | Ghi nguyên tử `tempfile` + `os.replace()`; rollback 1 lệnh CLI |
| **[5] Serving & Reload** | `uvicorn spam_detection.api:app` (`api.py`, `Dockerfile`) | `MODEL_PATH`, HTTP JSON (`text` / `texts`) | `MODEL_PATH`, `REQUEST_LOG_PATH`, `DRIFT_REPORT_PATH` | Phản hồi 3 lớp, `POST /reload`, `/metrics` (5 series), `logs/requests.jsonl` ẩn danh | `lifespan` fail-fast; Pydantic `422`; 21 test `test_api.py` (gồm hot-reload & 0% raw SMS) |
| **[6] Giám sát & Drift** | `python -m spam_detection.drift`, Prometheus, Grafana | `reference_features.csv` + `logs/requests.jsonl` | `drift.window=500`, `p_value=0.05`, `share_threshold=0.5` | `reports/drift_latest.json`, `GET /drift`, gauge `sms_drift_detected` (0/1), Grafana 5 panel | KS 2 mẫu (5 đặc trưng) + Chi-square 3 lớp; 4 test `test_drift.py` |

---

## 2. Kiến trúc Triển khai 10 Thành phần & Hợp đồng Giao diện

![Kiến trúc tổng thể 10 thành phần hệ thống MLOps v0.2.0](figures/06_system_architecture.png)

*Hình 3.2: Triển khai 10 thành phần phần mềm: tầng Offline Ingestion/Preprocess/Train/Registry (hàng trên), tầng Online Serving/Monitoring/Drift chạy qua Docker Compose (hàng giữa) và lớp DVC/CI-CD (hàng dưới).*

### Hợp đồng giao diện 9 module (`src/spam_detection/`)

| Module | Giao diện công khai | Trách nhiệm chính |
|---|---|---|
| `__init__.py` | `LABELS`, `HAM_LABEL`, `THREAT_LABELS`, `__version__` | Hằng số dùng chung 3 lớp `("ham", "spam", "smishing")` |
| `data.py` | `download`, `download_mendeley`, `load_incoming`, `load_all_sources`, `split_train_val_test` | Nạp đa nguồn, xác thực SHA-256, auto-scan `data/incoming/`, chia 70/15/15 |
| `preprocess.py` | `TextPreprocessor`, `clean_dataset`, `run_preprocess` | Tiền xử lý 2 tầng (offline dedup/conflict + online sklearn Transformer) |
| `model.py` | `build_pipeline(name, cfg)` | Ghép `Pipeline([("prep", ...), ("tfidf", ...), ("clf", ...)])` |
| `evaluate.py` | `predict_proba_matrix`, `predict_with_threshold`, `evaluate`, `select_best_threshold`, `threshold_sweep`, `compute_learning_curve`, `save_evaluation_report` | Đánh giá 3 lớp, chọn ngưỡng trên `val`, Learning Curve & xuất báo cáo Markdown |
| `registry.py` | `get_production`, `set_production`, `atomic_copy_artifact` | Registry dạng file ghi nguyên tử (`os.replace`) + lịch sử `history.jsonl` |
| `promote.py` | `decide`, `evaluate_and_promote`, CLI `--run-id [--force]` | Cổng kiểm duyệt đa tiêu chí + rollback thủ công |
| `drift.py` | `extract_single_text_features`, `save_reference_features`, `detect_feature_drift`, `detect_label_shift`, `run_drift_check` | Giám sát Data/Label Drift 3 lớp ẩn danh bằng SciPy |
| `train.py` / `api.py` | `@hydra.main` · 7 FastAPI routes (`/health`, `/model`, `/reload`, `/metrics`, `/drift`, `/predict`, `/predict/batch`) | Điểm vào huấn luyện khép kín & dịch vụ phục vụ REST API |

---

## 3. Luồng Vận hành Theo Thời gian & Cây Quyết định Drift → Retrain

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
    D->>A: Ghi reports/drift_latest.json (GET /drift & gauge sms_drift_detected)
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

## 4. Bảng Quyết định Kỹ thuật (Decision Log) & Ma trận Xử lý Lỗi

### 4.1 Các quyết định kiến trúc cốt lõi

| # | Quyết định | Lựa chọn cài đặt (`v0.2.0`) | Lý do & Đánh đổi chấp nhận |
|---|---|---|---|
| **1** | Nguồn dữ liệu bổ sung | Mendeley `Dataset_10191.csv` (3 lớp, SHA-256) thay vì NUS SMS (100% `ham`) | Bổ sung lớp `smishing` + 3.628 tin đe dọa duy nhất, không bị lệch 80:1 |
| **2** | Xử lý trùng & xung đột | Khử 6.438 dòng trùng; tinh chỉnh 196 `uci:spam → smishing`; loại 232 xung đột mơ hồ | Đạt **0% overlap** giữa 3 tập `train/val/test`, tránh ảo điểm |
| **3** | Chống *train–serve skew* | Đóng gói `TextPreprocessor` ngay trong `sklearn.Pipeline` | Serving tự thực thi đúng 100% logic tiền xử lý lúc train |
| **4** | Tách 3 tập `70/15/15` | Chọn ngưỡng độc lập trên `val` (`0.60`), giữ kín `test` | Không rò rỉ tập test vào quyết định siêu tham số/ngưỡng |
| **5** | Promotion Gate đa tiêu chí | `macro_f1 >= prod` **VÀ** `ham_specificity >= 0.95` | Ngăn mọi bản tăng F1 bằng cách chặn nhầm tin nhắn hợp lệ |
| **6** | Kiến trúc gọn nhẹ CPU | File Registry nguyên tử + `POST /reload` + Hydra + `dvc.yaml` (không dùng Airflow/MLflow Server/K8s) | Artifact `461 KB`, API `3,56 ms`, 50 test `~2s` — tránh over-engineering |
| **7** | Privacy-by-Design | Chỉ lưu 5 đặc trưng số ẩn danh vào log & reference features | **0% raw SMS** lưu ra đĩa (có unit test bảo vệ) |

### 4.2 Ma trận 10 Tình huống Lỗi & Cơ chế Bảo vệ (Failure-Mode Matrix)

| Bước | Tình huống sự cố | Cơ chế bảo vệ trong mã nguồn | Trạng thái |
|---|---|---|---|
| **[1] Data** | File Mendeley tải bị lỗi/lệch byte | `download_mendeley()` kiểm tra SHA-256 (`68f464b4...`); lệch hash ném `RuntimeError` | Đã kiểm chứng |
| **[1] Preprocess** | Trùng lặp & xung đột nhãn đa nguồn | `clean_dataset()` khử trùng, tinh chỉnh `prefer_more_specific`, loại xung đột mơ hồ | Đã test (`test_preprocess.py`) |
| **[2] Train** | Thiếu `WANDB_API_KEY` khi bật `wandb.enabled=true` | `_init_wandb()` cảnh báo và tiếp tục chạy bình thường | Đã cài đặt (`train.py`) |
| **[2] Train** | Đổi cột schema `metrics_history.csv` (2 lớp → 3 lớp) | `_append_history()` tự gộp header cũ + mới, xuất chuẩn LF (`\n`) | Đã test (`test_train.py`) |
| **[3] Promote** | Candidate có `macro_f1` cao nhưng `ham_specificity < 0.95` | Cổng phụ `min_ham_specificity` trả `REJECTED`, giữ bản cũ | Đã test (`test_registry_promote.py`) |
| **[4] Registry** | Đọc/ghi `model.joblib` đồng thời | `tempfile` + `os.replace()` đảm bảo cập nhật nguyên tử | Đã test (`test_registry_promote.py`) |
| **[5] Serving** | Thiếu `MODEL_PATH` khi khởi động API | `lifespan` fail-fast bằng `RuntimeError` hướng dẫn chạy `train` | Đã test (`test_api.py`) |
| **[5] Serving** | Cập nhật bản mới không muốn restart container | `POST /reload` nạp nóng artifact mới vào `app.state.artifact` | Đã test (`test_api.py` & Docker) |
| **[5] Serving** | Payload rỗng/quá dài/batch > 256 hoặc lỗi I/O ghi log | Pydantic chặn `422`; `_log_anonymous_metadata()` bọc `try/except OSError` | Đã test (10 ca `422`) |
| **[6] Drift** | Chưa có log khi chạy `drift.py` | Trả JSON `status: "insufficient_data"`, `drift_detected: false` | Đã test (`test_drift.py`) |
