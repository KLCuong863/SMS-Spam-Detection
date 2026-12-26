# Kiến Trúc Hệ Thống, Cấu Trúc Dự Án & CI/CD — `sms_v2`

> Tài liệu kỹ thuật tổng quan của nhánh **`sms_v2`** (đã tích hợp trọn bộ **Auto-Updating Drift**, **Retrain Watcher**, **Cô lập cụm Docker v2**, **Offline/LAN Model Transfer** và bộ kiểm thử **77 tests A→Z**).

---

## 1. Tổng Quan Kiến Trúc Hệ Thống (`sms_v2`)

Hệ thống `SMS-Spam-Detection` vận hành thuần **CPU** cho bài toán phân loại tin nhắn SMS tiếng Anh thành **3 lớp** (`ham` / `spam` / `smishing`), tách rõ **3 tầng độc lập**:

1. **Tầng Offline Training & Governance:** Nạp đa nguồn (UCI + Mendeley SHA-256 + drop-in `data/incoming/`) → Tiền xử lý 2 tầng (`clean_dataset` khử trùng 0% overlap + `TextPreprocessor` nhúng trong `sklearn.Pipeline`) → Chia 3 tập `70/15/15` → Chọn ngưỡng trên `val` (`0.60`) → Promotion Gate đa tiêu chí (`macro_f1 >= prod` & `ham_specificity >= 0.95`) → Atomic File Registry (`os.replace`) → Tự gọi `POST /reload` (tùy chọn).
2. **Tầng Online Serving & Auto-Drift (`sms-spam-v2` trên `:8001` / `:19091` / `:3001`):** FastAPI 9 endpoints + `AutoDriftMonitor` chạy nền bất đồng bộ (dual-trigger `every_n_requests=50` + `interval_seconds=60`, guardrails `min_samples=30`, `cooldown=10s`, no-op skip, atomic write) → Prometheus v2 scrape mỗi `15s` → Grafana v2 Dashboard 11 panels + Unified Alerting (`severity: warning`).
3. **Tầng Offline / LAN Deployment (`sms-spam-offline` trên Máy B không cần Internet):** Máy A xuất 3 Docker image đa kiến trúc (`linux/amd64`, `linux/arm64`) lên LAN Registry (`:1111`), đóng gói `sms-model.zip` (SHA-256 + `manifest.json`) qua `model_transfer.py` và phát qua HTTP file server (`:2222`). Máy B tải về, xác thực SHA-256, cài đặt nguyên tử và chạy FastAPI ở chế độ **chỉ dự đoán (`DRIFT_AUTO_ENABLED=false`, `REQUEST_LOG_PATH=""`)**.

```mermaid
flowchart LR
    subgraph OFFLINE_TRAIN ["1. Offline Data, Train & Registry (CPU)"]
        SRC[("Đa nguồn:<br/>UCI · Mendeley (SHA-256)<br/>+ data/incoming/*")] --> PREP["data.py + preprocess.py<br/>0% overlap · 70/15/15"]
        WATCH["retrain_watcher.py<br/>Theo dõi data/incoming/"] -. "file mới (SHA-256)" .-> TRAIN
        PREP --> TRAIN["train.py (Hydra)<br/>Pipeline(TextPreprocessor -> TF-IDF -> LogReg/NB)<br/>Chọn ngưỡng Val = 0.60"]
        TRAIN --> GATE{"promote.py<br/>macro_f1 >= prod &<br/>ham_specificity >= 0.95?"}
        GATE -- "PASS (os.replace)" --> REG[("models/model.joblib<br/>registry/production.json<br/>reference_features.csv")]
        GATE -- "REJECT" --> KEEP["Giữ bản Production cũ"]
    end

    subgraph ONLINE_V2 ["2. Online Stack: sms-spam-v2 (:8001 / :19091 / :3001)"]
        REG -->|"lifespan / POST /reload"| API2["api.py (9 endpoints)<br/>/predict · /batch · /reload<br/>/drift · /drift/check · /drift/history"]
        API2 -->|"0% raw SMS"| LOG2[("logs/requests_v2.jsonl")]
        API2 -->|"every_n=50 / 60s"| MON["drift_monitor.py + drift.py<br/>KS 2 mẫu + Chi2 3 lớp (atomic)"]
        REG --> MON
        LOG2 --> MON
        MON --> DREP[("drift_latest_v2.json<br/>drift_history_v2.jsonl")]
        API2 -->|"/metrics (14+ series)"| PROM2["Prometheus v2 (:19091)"]
        PROM2 --> GRAF2["Grafana v2 (:3001)<br/>11 Panels + alerts.yml (Warning)"]
    end

    subgraph LAN_OFFLINE ["3. Offline / LAN Deployment (Máy B không Internet)"]
        REG -->|"model_transfer.py export"| ZIP[("sms-model.zip<br/>SHA-256 + manifest.json")]
        ZIP -->|"LAN :2222 + Registry :1111"| INST["install_offline_deployment.sh<br/>Verify SHA-256 + Zip Bomb guard"]
        INST --> API_OFF["Offline API (Prediction-Only)<br/>DRIFT_AUTO_ENABLED=false<br/>REQUEST_LOG_PATH=''"]
    end
```

---

## 2. Cấu Trúc Thư Mục & Hợp Đồng 12 Module (`sms_v2`)

```text
SMS-Spam-Detection/
├── .github/workflows/ci.yaml          # CI/CD 2 job: test (77 tests + train + summary) -> docker (9 API smoke)
├── .gitattributes                     # Ép *.sh dùng LF cho tương thích Linux/WSL2
├── .pre-commit-config.yaml            # 6 hooks tự động (ruff, ruff-format, check-yaml, large-files, whitespace, eof)
├── .env.example                       # Mẫu biến môi trường cho port v2 & cấu hình Auto-Drift
├── conf/config.yaml                   # Cấu hình Hydra tập trung toàn hệ thống (data, preprocess, models, train, promote, drift)
├── dvc.yaml                           # Đồ thị 3 stage DVC: download -> preprocess -> train
├── Dockerfile                         # Image suy luận CPU python:3.11-slim
├── docker-compose.yml                 # Stack v2 cô lập (name: sms-spam-v2, :8001 / :19091 / :3001)
├── docker-compose.offline.yml         # Stack Offline/LAN chỉ dự đoán (name: sms-spam-offline, DRIFT_AUTO_ENABLED=false)
├── demo/                              # Bộ 30 mẫu kiểm thử chưa từng thấy (demo_test.csv, demo_api_payloads.json)
├── docs/
│   ├── SYSTEM_ARCHITECTURE_V2.md      # Tài liệu kiến trúc, cấu trúc & CI/CD này
│   ├── CHANGELOG_V1_TO_V2.md          # So sánh đầy đủ mọi cập nhật từ v1 lên sms_v2
│   ├── ONLINE_OFFLINE_FAILOVER_DESIGN.md # Thiết kế & đánh giá 10 kịch bản Online -> Offline Failover
│   └── lan-deployment-guide.md        # Hướng dẫn triển khai LAN (cổng 1111/2222)
├── monitoring/                        # Cấu hình Prometheus & Grafana 5 panel gốc cho v1 (giữ nguyên vẹn)
├── monitoring_v2/                     # Cấu hình Prometheus v2 & Grafana 11 panel + Alerting riêng cho v2
├── scripts/
│   ├── start_lan_registry.sh          # Chạy LAN Docker Registry v2 (mặc định :1111)
│   ├── export_offline_deployment.sh   # Build/push multi-arch images + đóng gói assets & in SHA-256
│   ├── serve_lan_deployment.sh        # Mở HTTP file server nội bộ (mặc định :2222)
│   └── install_offline_deployment.sh  # Tải, kiểm tra SHA-256, pull images & khởi chạy trên Máy B
├── src/spam_detection/                # 12 module Python chuẩn src-layout
│   ├── __init__.py                    # Hằng số LABELS = ("ham", "spam", "smishing")
│   ├── data.py                        # Nạp đa nguồn (UCI + Mendeley SHA-256 + data/incoming/), chia 70/15/15
│   ├── preprocess.py                  # Tiền xử lý 2 tầng (offline dedup/conflict + online TextPreprocessor)
│   ├── model.py                       # Pipeline(prep -> tfidf -> logreg / naive_bayes)
│   ├── evaluate.py                    # Đánh giá 3 lớp, chọn ngưỡng Val, Learning Curve, báo cáo Markdown
│   ├── registry.py                    # File-based Atomic Registry (tempfile + os.replace) & history.jsonl
│   ├── promote.py                     # Promotion Gate đa tiêu chí (macro_f1 & min_ham_specificity) + rollback CLI
│   ├── drift.py                       # KS 2 mẫu (5 feature) + Chi2 3 lớp, atomic write, min_samples, history, trim, --watch
│   ├── drift_monitor.py               # AutoDriftMonitor chạy nền (dual-trigger + cooldown + lock + no-op skip)
│   ├── retrain_watcher.py             # Theo dõi data/incoming/ (SHA-256) tự chạy train + Promotion Gate + reload
│   ├── model_transfer.py              # Export/Install sms-model.zip (SHA-256, --expected-sha256, Zip Bomb guard, os.replace)
│   ├── train.py                       # Nhạc trưởng Hydra + hook tùy chọn POST /reload
│   └── api.py                         # FastAPI 9 endpoints + 14+ Prometheus metrics + AutoDriftMonitor lifespan
└── tests/                             # Bộ kiểm thử A->Z: 11 file, 77 tests
```

---

## 3. Hợp Đồng API (9 Endpoints) & Bộ Chỉ Số Prometheus

### 3.1 9 Endpoints trên FastAPI (`src/spam_detection/api.py`)

| Endpoint | Method | Chức năng |
|---|---|---|
| `/health` | `GET` | Kiểm tra liveness, trả `status`, `model_name`, `labels` |
| `/model` | `GET` | Trả `model_name`, `threshold`, `run_id`, `data_fingerprint` và metadata `production.json` |
| `/reload` | `POST` | Nạp nóng `models/model.joblib` không downtime + tự làm mới drift check (nếu auto-drift bật) |
| `/predict` | `POST` | Suy luận 1 SMS (`1..5000` ký tự, `422` nếu rỗng/lỗi) → nhãn 3 lớp + xác suất + `latency_ms` |
| `/predict/batch` | `POST` | Suy luận lô `1..256` SMS → danh sách dự đoán + `latency_ms` |
| `/metrics` | `GET` | Xuất toàn bộ chỉ số Prometheus (`14+` series) |
| `/drift` | `GET` | Trả báo cáo drift mới nhất (hoặc `no_report` nếu chưa có) |
| `/drift/check` | `POST` | Kích hoạt chạy kiểm tra drift tức thì (`?force=true|false`) |
| `/drift/history` | `GET` | Trả lịch sử drift gọn ẩn danh (`?limit=1..500`, `422` nếu vượt biên) |

### 3.2 Bộ Chỉ Số Prometheus (`GET /metrics`)

- **Nhóm Serving (5 series gốc):** `sms_predictions_total{label, model_name}`, `sms_request_latency_seconds{endpoint}`, `sms_input_chars`, `sms_model_info{model_name}`, `sms_drift_detected`.
- **Nhóm Auto-Drift chi tiết (mới ở `sms_v2`):** `sms_feature_drift_detected`, `sms_label_shift_detected`, `sms_drift_share`, `sms_drift_feature_pvalue{feature}`, `sms_drift_feature_ks_stat{feature}`, `sms_label_shift_pvalue`, `sms_drift_window_samples`, `sms_drift_last_check_timestamp_seconds`, `sms_drift_checks_total{trigger, status}`.

---

## 4. Cô Lập 3 Cụm Docker Compose (Chạy Song Song Không Xung Đột)

| Thuộc tính | Cụm **v1** (`feat/cuong-env`) | Cụm **v2 Online** (`sms_v2` — `docker-compose.yml`) | Cụm **Offline** (`docker-compose.offline.yml`) |
|---|---|---|---|
| **Compose Project (`name:`)** | `sms-spam-detection` | `sms-spam-v2` | `sms-spam-offline` |
| **Image API** | `sms-spam-api:latest` | `sms-spam-api:v2` | `${REGISTRY_HOST}/sms-spam-api:latest` |
| **API Port** | `8000` | `${API_PORT:-8001}` | `${API_PORT:-8000}` |
| **Prometheus Port** | `19090` | `${PROMETHEUS_PORT:-19091}` *(tránh dải Windows `9081-9180`)* | `${PROMETHEUS_PORT:-19090}` |
| **Grafana Port** | `3000` | `${GRAFANA_PORT:-3001}` | `${GRAFANA_PORT:-3000}` |
| **Thư mục Monitoring** | `monitoring/` (5 panels) | `monitoring_v2/` (11 panels + `alerts.yml`) | `monitoring/` (Grafana tắt update/plugin online) |
| **Auto-Drift & Log** | Thủ công CLI (`requests.jsonl`) | Tự động (`requests_v2.jsonl`, `drift_latest_v2.json`, `drift_history_v2.jsonl`) | Tắt hoàn toàn (`DRIFT_AUTO_ENABLED=false`, `REQUEST_LOG_PATH=""`) |

---

## 5. Quy Trình CI/CD (`.github/workflows/ci.yaml`) & Cổng Kiểm Thử A→Z

### 5.1 3 Lớp Cổng Tự Động
1. **Local Pre-commit (`.pre-commit-config.yaml`):** 6 hooks chạy trước mỗi commit (`trailing-whitespace`, `end-of-file-fixer`, `check-yaml`, `check-added-large-files`, `ruff`, `ruff-format`).
2. **CI Job 1 — `test` (`permissions: contents: read`):**
   - Python 3.11 → `pip install -r requirements.txt && pip install -e .`
   - `ruff check .` & `ruff format --check .`
   - `python -m spam_detection.data` & `python -m spam_detection.preprocess`
   - `pytest -v` (**77 bài kiểm thử A→Z**)
   - `docker compose config -q` (và xác thực `docker-compose.offline.yml`)
   - `python -m spam_detection.train` → đẩy `reports/evaluation_report.md` lên `$GITHUB_STEP_SUMMARY`
   - Upload artifacts `reports/` và `models/` sang Job 2.
3. **CI Job 2 — `docker` (`needs: test`):**
   - Tải lại đúng artifacts `model` & `reports` từ Job 1 (**không train lại**).
   - Build `docker build -t sms-spam-api:v2 .` và khởi chạy container `api-v2` trên cổng `:8001`.
   - Smoke test đủ **9 endpoints**: `/health`, `/model`, `POST /reload`, `/metrics` (kiểm `sms_model_info` & `sms_feature_drift_detected`), `/drift`, `POST /drift/check`, `GET /drift/history?limit=10`, `/predict`, `/predict/batch`.

### 5.2 Ma Trận Bộ Kiểm Thử A→Z (11 File — 77 Tests)

| File Test | Số Test | Phạm vi kiểm chứng |
|---|---:|---|
| `tests/test_data.py` | 7 | Tải UCI/Mendeley (`@slow`), nhãn hợp lệ, chia 3 tập tái lập, auto-discover `data/incoming/` |
| `tests/test_preprocess.py` | 4 | `TextPreprocessor` thực thể, khử trùng & tinh chỉnh xung đột nhãn, `joblib` round-trip, `run_preprocess` |
| `tests/test_model.py` | 8 | Fit/predict/proba 3 lớp (`logreg`/`naive_bayes`), 11 trường `evaluate`, `select_best_threshold`, Learning Curve, Markdown report |
| `tests/test_train.py` | 2 | `_append_history` chuẩn LF & tự migrate schema |
| `tests/test_registry_promote.py` | 4 | Atomic `os.replace`, `history.jsonl`, Promotion Gate đa tiêu chí (`macro_f1` + `min_ham_specificity`) + `force` |
| `tests/test_drift.py` | 6 | 5 đặc trưng ẩn danh, KS-test, Chi2 3 lớp, `min_samples`, `missing_reference_ok`, `drift_history.jsonl`, `trim_request_log`, chống dòng JSON hỏng |
| `tests/test_drift_monitor.py` | 2 | No-op skip / cooldown / force, E2E FastAPI `AutoDriftMonitor` (`Normal → Surge` tự bật `drift_detected=True`, 10+ gauges, 0% raw SMS) |
| `tests/test_retrain_watcher.py` | 2 | Fingerprint `data/incoming/`, bỏ qua khi không đổi, retry khi train fail, `_notify_api_reload` an toàn khi mất kết nối |
| `tests/test_model_transfer.py` | 15 | Export/Install ZIP, `--expected-sha256`, chặn giả mạo SHA-256 & bảo toàn model cũ, chặn path traversal/file lạ, 7 biến thể manifest lỗi, **chặn Zip Bomb giữa stream**, CLI exit codes `0`/`2` |
| `tests/test_api.py` | 22 | Đầy đủ endpoint, 10 ca `422`, hot-reload, chống hỏng file `drift_latest.json`, 0% raw SMS trong log, fail-fast thiếu model |
| `tests/test_e2e_v2.py` | 5 | **Luồng E2E A→Z khép kín** (clean → split → train → promote → online auto-drift → bundle transfer → offline prediction-only), hợp đồng Compose v2 & offline, nhất quán `monitoring/` vs `monitoring_v2/`, bộ `demo/` 30 mẫu, kiểm tra LF & bash shebang cho 4 script `.sh` |
| **Tổng cộng** | **77** | **Toàn bộ 77/77 PASS cục bộ (~3.1s)** |
