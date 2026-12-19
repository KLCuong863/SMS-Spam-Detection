# Chuyên đề 4: Serving API, Giám sát Drift 3 lớp, Kiểm thử & CI/CD

> Tài liệu mô tả chi tiết tầng triển khai phục vụ (`src/spam_detection/api.py`, `Dockerfile`, `docker-compose.yml`), benchmark độ trễ thực tế, giám sát Prometheus/Grafana & Drift 3 lớp (`src/spam_detection/drift.py`), bộ 50 bài kiểm thử tự động (`tests/`) và quy trình CI/CD 2 job (`.github/workflows/ci.yaml`).

---

## 1. FastAPI Serving 3 lớp & Hot-Reload (`src/spam_detection/api.py`)

### 1.1 Danh mục 7 Endpoint

| Endpoint | Phương thức | Vai trò & Hợp đồng phản hồi |
|---|---|---|
| `/health` | `GET` | Trả `{"status": "ok", "model_name": "logreg", "labels": ["ham", "spam", "smishing"]}` |
| `/model` | `GET` | Trả `model_name`, `labels`, `threshold` (`0.6`), `run_id`, `data_fingerprint` (SHA-256) và bản ghi `models/registry/production.json` |
| **`/reload`** | **`POST`** | **Nạp nóng** `models/model.joblib` vào `app.state.artifact` không cần restart container (trả `503` nếu thiếu file) |
| `/predict` | `POST` | Suy luận **Online** 1 tin (1–5.000 ký tự, chặn chuỗi rỗng `422`) → `{label, confidence, threat_probability, probabilities, model_name, latency_ms}` |
| `/predict/batch` | `POST` | Suy luận **Batch** 1–256 tin/request (validate từng phần tử `422`) → `{predictions, model_name, latency_ms}` |
| `/metrics` | `GET` | Xuất 5 series chỉ số chuẩn Prometheus (`sms_predictions_total`, `sms_request_latency_seconds`, `sms_input_chars`, `sms_model_info`, `sms_drift_detected`) |
| `/drift` | `GET` | Đọc `reports/drift_latest.json` và đồng bộ gauge `sms_drift_detected` (0/1) |

### 1.2 Benchmark Độ trễ & Thông lượng Thực tế (`models/model.joblib` = `461,4 KB`)
Đo trực tiếp trên `FastAPI TestClient` (bao gồm trọn chuỗi `TextPreprocessor` → `TfidfVectorizer` 8.000 chiều → `LogisticRegression` 3 lớp → ghi log ẩn danh):

| Chế độ phục vụ | p50 / request | p95 / request | Thời gian TB / tin | Thông lượng ước tính | So với Online |
|---|---:|---:|---:|---:|---:|
| Online (`POST /predict`, 1 tin) | **3,56 ms** | **6,68 ms** | 4,125 ms/tin | ~242 tin/s | 1,0× |
| Batch 10 (`POST /predict/batch`) | **5,72 ms** | **11,84 ms** | 0,644 ms/tin | ~1.553 tin/s | ~6,4× |
| Batch 50 (`POST /predict/batch`) | **16,58 ms** | **36,83 ms** | **0,377 ms/tin** | **~2.655 tin/s** | **~11,0×** |

![Benchmark độ trễ và thông lượng Serving 3 lớp](figures/07_serving_latency_benchmark.png)

*Hình 4.1: Độ trễ p50/p95 (A) và thông lượng tin/giây (B) giữa chế độ Online và Batch cho mô hình 3 lớp `v0.2.0`.*

---

## 2. Đóng gói Docker, Docker Compose & Giám sát Prometheus / Grafana

- **`Dockerfile`:** dùng `python:3.11-slim`, đặt `COPY requirements.txt` + `pip install` trước `COPY src/ conf/ models/` để giữ layer cache khi sửa code; `.dockerignore` loại trừ `.git`, `data`, `logs`, `tests`, `.env*` và các tệp riêng tư.
- **`docker-compose.yml` (3 dịch vụ):**
  - `api` (`:8000`): FastAPI phục vụ 7 endpoint, mount volume `./models`, `./logs`, `./reports`.
  - `prometheus` (`:9090`, `prom/prometheus:v2.55.1`): scrape `http://api:8000/metrics` mỗi 15 giây theo `monitoring/prometheus.yml`.
  - `grafana` (`:3000`, `grafana/grafana:11.3.0`, `admin/admin`): tự nạp datasource Prometheus và dashboard `monitoring/grafana/dashboards/sms_spam.json` gồm 5 panel (*Predictions/min by Label*, *Inference Latency p95 (ms)*, *Total Predictions*, *Drift Status (0/1)*, *Threat Ratio (Spam + Smishing)*).

---

## 3. Phát hiện Drift 3 lớp Ẩn danh (`src/spam_detection/drift.py`)

- **Bảo vệ quyền riêng tư (PII):** API ghi `logs/requests.jsonl` chỉ gồm 5 đặc trưng số (`n_chars`, `n_words`, `digit_ratio`, `upper_ratio`, `has_url`) + nhãn dự đoán + `threat_probability` — **tuyệt đối 0% raw SMS**.
- **Hai phép kiểm định thống kê (`scipy.stats`):**
  1. **Feature Drift (`ks_2samp`):** so sánh cửa sổ 500 request gần nhất với 6.366 mẫu tham chiếu (`reports/reference_features.csv`) qua thống kê $D_{\text{KS}} = \sup_x |F_{\text{ref}}(x) - F_{\text{cur}}(x)|$; gắn cờ đặc trưng trôi khi $p < 0,05$ và bật Feature Drift khi $\text{drift\_share} \ge 0,50$ (ít nhất 3/5 đặc trưng).
  2. **Label Shift 3 lớp (`chisquare`):** kiểm định $\chi^2 = \sum_c (O_c - E_c)^2 / E_c$ đối chiếu phân bố dự đoán `ham / spam / smishing` với tỷ lệ gốc `53,74% / 20,63% / 25,64%` ($p < 0,05$).
- **Bảng số liệu chi tiết 5 đặc trưng KS-Test & Label Shift 3 lớp:**

| Đặc trưng / Kiểm định | Reference Mean (`train`, 6.366) | Normal Test Mean (1.365) | Normal $D_{\text{KS}}$ ($p$-value) | Smishing Surge Mean (250) | Surge $D_{\text{KS}}$ ($p$-value) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `n_chars` | `104,78` | `105,47` | `0,0178` (`0,8589`) | **`123,30`** | **`0,3160`** (`< 10⁻⁴`) |
| `n_words` | `19,91` | `19,92` | `0,0194` (`0,7806`) | **`21,21`** | **`0,2491`** (`< 10⁻⁴`) |
| `digit_ratio` | `0,0509` | `0,0520` | `0,0210` (`0,6955`) | **`0,1098`** | **`0,4396`** (`< 10⁻⁴`) |
| `upper_ratio` | `0,0421` | `0,0430` | `0,0164` (`0,9169`) | **`0,0763`** | **`0,2801`** (`< 10⁻⁴`) |
| `has_url` | `0,0657` | `0,0542` | `0,0114` (`0,9981`) | **`0,3440`** | **`0,2783`** (`< 10⁻⁴`) |
| **Chi-square Label Shift** | `53,7% / 20,6% / 25,6%` | `53,8% / 20,6% / 25,6%` | $p = 0,9993$ (**OK**) | **`12,0% / 0,0% / 88,0%`** | $p < 10^{-4}$ (**SHIFT**) |

- **Nguyên lý vận hành:** Data Drift đóng vai trò **Cảnh báo theo dõi (Warning)**; việc thay thế mô hình production chỉ diễn ra sau khi bổ sung dữ liệu có nhãn mới vào `data/incoming/` và vượt qua **Promotion Gate đa tiêu chí**.

![Phân tích KS Feature Drift và Chi-square Label Shift 3 lớp](figures/08_drift_detection_analysis.png)

*Hình 4.2: Kiểm chứng `drift.py` — trên tập Test thường: `0/5` feature drift & Chi2 `p = 0,999` (`drift_detected = False`); trên kịch bản Smishing Surge (250 tin): `5/5` feature drift & Chi2 `p < 0,0001` (`drift_detected = True`).*

---

## 4. Chiến lược Kiểm thử 50 Tests (`tests/`) & Pipeline CI/CD 2 Job

### 4.1 Phủ kiểm thử 50 bài test tự động (`pytest -v` ~2,35s; 48 fast offline tests ~1,44s; tổng độ phủ mã `78,1%`)

| File test | Số cases | Trọng tâm kiểm chứng |
|---|---:|---|
| `tests/test_data.py` | 7 | Đọc file thật UCI & Mendeley (`@slow`), chia 3 tập rời nhau & tái lập, auto-discovery `data/incoming/*.{csv,jsonl}` |
| `tests/test_preprocess.py` | 4 | Chuẩn hóa thực thể (`__URL__`/`__PHONE__`/`__MONEY__`/HTML), khử trùng + tinh chỉnh `uci:spam → smishing`, `joblib` round-trip, E2E `run_preprocess` |
| `tests/test_model.py` | 8 | Fit/predict/proba 3 lớp, 11 trường `evaluate` + 3×3 CM + `log_loss < 1.0`, `select_best_threshold`, Learning Curve, báo cáo Markdown |
| `tests/test_train.py` | 2 | `_append_history` chuẩn LF (không CRLF), tự migrate schema cột mới & không rewrite thừa |
| `tests/test_registry_promote.py` | 4 | `decide`, ghi nguyên tử `os.replace`, Promotion Gate chặn cả giảm `macro_f1` lẫn `ham_specificity < 0.95` & hỗ trợ `force=True` |
| `tests/test_drift.py` | 4 | 5 đặc trưng ẩn danh, KS-test, Chi-square 3 lớp, E2E `run_drift_check` (0% raw text, `insufficient_data` an toàn) |
| `tests/test_api.py` | 21 | 7 endpoint (gồm `POST /reload`), 10 ca validation `422`, fail-fast `RuntimeError`, **test bảo mật khẳng định 0% raw SMS trong log** |

**Độ phủ mã nguồn đo thực tế (`Python 3.12.2 sys.monitoring` trên `50/50` tests):** Tổng **`78,1%`** (`1.304 / 1.670` dòng thực thi) — `__init__.py` `100,0%`, `api.py` `98,4%`, `preprocess.py` `96,5%`, `evaluate.py` `95,0%`, `model.py` `92,0%`, `registry.py` `88,4%`, `drift.py` `82,8%`, `promote.py` `73,2%`, `data.py` `71,5%`, `train.py` `19,7%` *(chạy E2E tại CI Job 1; ưu tiên bổ sung smoke test tổng hợp ở bản tiếp theo)*.

### 4.2 Pipeline CI/CD 3 lớp cổng (`.pre-commit-config.yaml` & `.github/workflows/ci.yaml`)

| Lớp / Job | Chuỗi kiểm chứng tự động | Đầu ra / Điều kiện qua cổng |
|---|---|---|
| **Local Pre-commit** | 6 hooks (`whitespace`, `eof`, `check-yaml`, `large-files`, `ruff`, `ruff-format`) | Chặn lỗi cú pháp, format & YAML lỗi trước khi commit |
| **CI Job 1: `test`** (`permissions: contents: read`) | Python 3.11 → `ruff` → `data.py` → `preprocess.py` → `pytest -v` (50 tests) → `docker compose config -q` → `train.py` → đẩy `evaluation_report.md` lên **`$GITHUB_STEP_SUMMARY`** → upload artifacts `reports/` & `models/` | Toàn bộ 50 test, tiền xử lý, Compose & train 3 lớp đều xanh; truyền nguyên artifact `model` sang Job 2 |
| **CI Job 2: `docker`** (`needs: test`) | Download artifact `model` (**không train lại**) → `docker build -t sms-spam-api .` → chạy container → smoke test đủ **7 endpoint** (`/health`, `/model`, `POST /reload`, `/metrics`, `/drift`, `/predict`, `/predict/batch`) | Xác nhận container đóng gói đúng artifact từ Job 1 và phục vụ trọn vẹn 7 API |

### 4.3 Ghi nhận trung thực các hạng mục chưa kiểm thử cục bộ
- `conda env create -f environment.yaml` và `dvc repro` (`dvc.lock`): **UNTESTED** do máy phát triển chưa cài `conda`/`dvc`.
- Giao diện web Grafana tại `:3000` và provisioning `monitoring/grafana/provisioning/alerting/alerts.yml`: **UNTESTED / mở rộng ưu tiên tiếp theo** (đã xác thực `docker compose config -q`, build image và kiểm tra live 7 endpoint + `/metrics` từ container API).
