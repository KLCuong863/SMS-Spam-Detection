# SMS Spam Detection – MLOps (IT5414)


Repository: https://github.com/KLCuong863/SMS-Spam-Detection

Dự án nhóm môn **MLOps (IT5414)**: xây dựng pipeline end-to-end để huấn luyện, kiểm thử, đóng gói và phục vụ mô hình phát hiện tin nhắn SMS spam.

## Thông tin nhóm

| Họ tên    | MSSV   | Vai trò                          |
|-----------|--------|----------------------------------|
| Khổng Lê Cường | 20260095E | Thiết lập repository & môi trường (conda, `requirements.txt`, pre-commit, ruff), tổng hợp README |
| Ngô Việt Bắc | 20260102E | Dữ liệu & huấn luyện: `data.py`, `model.py`, `train.py`, `evaluate.py`, cấu hình Hydra |
| Nguyễn Thế Anh | 20260266E | Serving: FastAPI (`api.py`), Dockerfile, kiểm thử container |
| Hà Ngọc Huy | 20260084E | Kiểm thử & CI: `tests/`, GitHub Actions (`ci.yaml`) |

---

## A. Mục tiêu tổng thể

Dự án xây dựng một **pipeline MLOps tự động** để huấn luyện, kiểm thử, đóng gói và phục vụ (serving) mô hình phân loại tin nhắn SMS.

- **Đầu vào:** nội dung một tin nhắn SMS (hoặc danh sách tin nhắn ở chế độ batch).
- **Đầu ra:** nhãn `ham` (bình thường) hoặc `spam`, kèm xác suất `P(spam)` và độ trễ suy luận (`latency_ms`).

Mọi bước từ tải dữ liệu, chia train/test, huấn luyện, đánh giá đến build Docker image đều được cấu hình hóa và chạy lại được bằng một lệnh, đồng thời được kiểm tra tự động trên CI mỗi lần push/pull request. Nhóm **ưu tiên quy trình tái lập (reproducibility)** – cố định seed, pin version thư viện, tách config khỏi code – hơn là chạy đua độ chính xác. Mô hình cuối cùng được phục vụ qua REST API (`POST /predict`, `POST /predict/batch`) đóng gói trong Docker để có thể triển khai nhất quán trên mọi môi trường.

## B. Framework và cách tích hợp

| Framework | Vai trò cụ thể trong dự án |
|-----------|----------------------------|
| **scikit-learn** | Xây dựng `Pipeline(TfidfVectorizer → LogisticRegression / MultinomialNB)` trong `model.py`; chia dữ liệu stratified (`train_test_split`) trong `data.py`; tính precision/recall/F1/confusion matrix trong `evaluate.py`. Pipeline đảm bảo TF-IDF chỉ được `fit` trên tập train. |
| **Hydra + OmegaConf** | `train.py` dùng `@hydra.main` đọc `conf/config.yaml`. Toàn bộ siêu tham số (seed, test_size, max_features, ngram_range, C, alpha, threshold) nằm trong config và có thể override từ CLI, ví dụ `python -m spam_detection.train models.logreg.C=1.0`. Mỗi lần chạy, Hydra lưu config đã dùng vào `outputs/<ngày>/<giờ>/.hydra/`. |
| **joblib** | Lưu artifact `{pipeline, model_name, threshold}` vào `models/model.joblib`, được API và Docker image nạp lại. |
| **FastAPI + uvicorn + Pydantic + Prometheus** | `api.py` nạp model qua `lifespan` và cung cấp `GET /health`, `GET /model`, `GET /metrics` (Prometheus), `GET /drift`, `POST /predict`, `POST /predict/batch`. Ghi log chỉ metadata số ẩn danh (không lưu nội dung SMS) để giám sát drift. |
| **Model Registry & Promotion Gate** | `registry.py` + `promote.py` lưu `models/registry/production.json` bằng ghi nguyên tử (`os.replace`) và `history.jsonl`. Chỉ promote bản mới lên `models/model.joblib` nếu `f1_spam` tốt hơn bản hiện tại tối thiểu `min_delta` (chặn hồi quy chất lượng). |
| **Drift Detection (`scipy`)** | `drift.py` chạy kiểm định KS 2 mẫu (`ks_2samp`) trên 5 đặc trưng ẩn danh (`n_chars`, `n_words`, `digit_ratio`, `upper_ratio`, `has_url`) và Chi-square (`chisquare`) phát hiện trôi phân phối nhãn so với tập train. |
| **pytest (+ httpx/TestClient)** | `tests/` gồm 40 test bao phủ dữ liệu, mô hình, quét ngưỡng, lịch sử CSV, registry/promotion gate, drift detection và toàn bộ endpoint API. |
| **ruff + pre-commit** | ruff lint + format code (cấu hình trong `pyproject.toml`); pre-commit chạy ruff và các hook cơ bản (trailing-whitespace, end-of-file-fixer, check-yaml) trước mỗi commit. |
| **Docker + Docker Compose + Grafana** | `Dockerfile` (`python:3.11-slim`, giữ cache pip) và `docker-compose.yml` khởi chạy trọn bộ `api` (`:8000`) + `prometheus` (`:9090`) + `grafana` (`:3000`, dashboard cấu hình sẵn). |
| **DVC (`dvc.yaml`, tùy chọn)** | Khai báo 2 stage `download → train` gắn `deps`, `params` từ `conf/config.yaml` và `metrics` để tái lập pipeline bằng `dvc repro`. |
| **GitHub Actions** | `.github/workflows/ci.yaml` gồm 2 job: `test` (`ruff`, `pytest`, kiểm tra `docker compose config`, `train`, đẩy `evaluation_report.md` lên Job Summary, upload artifact `reports` & `model`) → `docker` (tải `model`, build & smoke test `/health`, `/model`, `/metrics`, `/drift`, `/predict`, `/predict/batch`). |
| **conda** | `environment.yaml` tạo môi trường Python 3.11; dependency được pin version trong `requirements.txt`. |
| **Weights & Biases (tùy chọn)** | Nếu đặt `wandb.enabled=true`, có `WANDB_API_KEY` (xem `.env.example`) và đã `pip install wandb`, metrics được log lên W&B. Mặc định luôn ghi ra `reports/` (`metrics.json`, `metrics_history.csv`, `confusion_matrix_*.csv`, `evaluation_report.md`). |

```mermaid
flowchart LR
    A[("UCI zip<br/>5,574 SMS")] --> B["data.py<br/>download · split 80/20"]
    C["conf/config.yaml<br/>Hydra / DVC"] --> D
    B --> D["train.py<br/>TF-IDF + LogReg / NB"]
    D --> P{"promote.py<br/>Tốt hơn production?"}
    P -- "Có" --> F[("registry/production.json<br/>models/model.joblib")]
    P -- "Không" --> K["Giữ bản cũ"]
    F --> G["api.py (FastAPI)<br/>/predict · /batch · /metrics · /drift"]
    G --> M["Prometheus :9090<br/>Grafana :3000"]
    G --> DR["drift.py (KS + Chi2)<br/>logs/requests.jsonl"]
    I["GitHub Actions CI"] -.-> |"Job 1: test -> Job 2: docker"| G

    classDef data fill:#E3F2FD,stroke:#1565C0,color:#0D47A1
    classDef cfg fill:#FFFDE7,stroke:#F9A825,color:#5D4037
    classDef train fill:#F3E5F5,stroke:#6A1B9A,color:#4A148C
    classDef serve fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20
    classDef monitor fill:#FFF3E0,stroke:#E65100,color:#BF360C
    class A,B data
    class C,P cfg
    class D,F,K train
    class G serve
    class M,DR,I monitor
```

## C. Dữ liệu

- **Nguồn:** [SMS Spam Collection – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), tải tự động từ `https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip`. File `SMSSpamCollection` dạng tab-separated, 2 cột: nhãn (`ham`/`spam`) và nội dung tin nhắn.
- **Số lượng:** 5.574 tin nhắn tiếng Anh, gồm 4.827 `ham` và 747 `spam` → **tỷ lệ spam ≈ 13,4%** (mất cân bằng lớp).
- **Chia train/test:** stratified 80/20 với `random_state = seed = 42` (lấy từ config) → 4.459 mẫu train, 1.115 mẫu test (149 spam). Stratify giữ tỷ lệ spam gần như bằng nhau ở hai tập. TF-IDF chỉ được fit trên tập train (nằm trong `Pipeline`).
- **Không commit dữ liệu thô:** `data/` được đưa vào `.gitignore`; dữ liệu được tải lại bằng `python -m spam_detection.data`.
- **Vì sao dùng F1 thay vì accuracy:** do chỉ ~13% là spam, một mô hình "luôn đoán ham" đã đạt accuracy ~87% nhưng hoàn toàn vô dụng. Vì vậy nhóm dùng **precision, recall và F1 của lớp `spam`** làm metric chính (F1 cân bằng giữa việc bắt được spam – recall – và không chặn nhầm tin nhắn thật – precision). Accuracy chỉ được báo cáo để tham khảo.

## D. Các mô hình dự kiến

| Mô hình | Vai trò | Siêu tham số chính (trong `conf/config.yaml`) |
|---------|---------|-----------------------------------------------|
| TF-IDF + **Logistic Regression** | Baseline, mô hình được phục vụ qua API | `C=10.0`, `max_iter=1000`, `random_state=seed` |
| TF-IDF + **Multinomial Naive Bayes** | Mô hình so sánh | `alpha=0.1` |

Tham số TF-IDF dùng chung: `max_features=5000`, `ngram_range=[1, 2]`, `lowercase=true`, `sublinear_tf=true`. Ngưỡng quyết định trên P(spam): `threshold=0.5`. Seed: `42`.

### Kết quả thực tế (tập test 1.115 mẫu, seed 42)

Kết quả từ lần chạy `python -m spam_detection.train` (chi tiết xem [reports/evaluation_report.md](reports/evaluation_report.md), [reports/metrics.json](reports/metrics.json) và báo cáo tổng hợp [reports/project_report.md](reports/project_report.md)):

| Mô hình | Precision (spam) | Recall (spam) | **F1 (spam)** | Specificity (ham) | ROC-AUC | PR-AUC | Log Loss | Accuracy (tham khảo) |
|---------|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.9926 | 0.8993 | **0.9437** | 0.9990 | 0.9922 | 0.9797 | 0.0530 | 0.9857 |
| TF-IDF + Multinomial NB | 0.9779 | 0.8926 | **0.9333** | 0.9969 | 0.9886 | 0.9712 | 0.0577 | 0.9830 |

Confusion matrix (hàng = nhãn thật, cột = dự đoán):

| Logistic Regression | pred_ham | pred_spam | | Naive Bayes | pred_ham | pred_spam |
|---|---|---|---|---|---|---|
| **true_ham** | 965 | 1 | | **true_ham** | 963 | 3 |
| **true_spam** | 15 | 134 | | **true_spam** | 16 | 133 |

Quét ngưỡng quyết định trên `logreg` (tính trực tiếp từ `P(spam)`, xem `reports/evaluation_report.md`):

| Ngưỡng `P(spam)` | Precision (spam) | Recall (spam) | **F1 (spam)** | FP (`ham→spam`) | FN (`spam→ham`) |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.9720 | 0.9329 | **0.9521** | 4 | 10 |
| 0.40 | 0.9786 | 0.9195 | 0.9481 | 3 | 12 |
| **0.50** *(mặc định)* | 0.9926 | 0.8993 | 0.9437 | 1 | 15 |
| 0.60 | 1.0000 | 0.8859 | 0.9395 | 0 | 17 |

---

## Hướng dẫn chạy

Mọi lệnh chạy từ thư mục gốc của repo.

### 1. Tạo môi trường

**Cách 1 – conda (khuyến nghị):**

```bash
conda env create -f environment.yaml
conda activate sms-spam
```

**Cách 2 – venv + pip** (nếu không có conda):

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -c "import spam_detection"   # kiểm tra package đã cài
```

**Pre-commit hook** (chạy ruff + các hook cơ bản trước mỗi commit):

```bash
pre-commit install
pre-commit run --all-files
```

Quy trình nhánh, Pull Request và quy ước commit: xem [CONTRIBUTING.md](CONTRIBUTING.md).

### 2. Tải dữ liệu

```bash
python -m spam_detection.data
# Loaded 5574 rows from data/raw/SMSSpamCollection
```

### 3. Huấn luyện

```bash
python -m spam_detection.train
# Override siêu tham số qua Hydra, ví dụ:
python -m spam_detection.train models.logreg.C=1.0 features.max_features=3000 train.serve_model=naive_bayes
```

Đầu ra: `models/model.joblib`, `reports/metrics.json`, `reports/metrics_history.csv`, `reports/confusion_matrix_<model>.csv`, `reports/evaluation_report.md`.

*(Tùy chọn: copy `.env.example` sang `.env` nếu muốn cấu hình `WANDB_API_KEY` hoặc `MODEL_PATH`.)*

### 4. Lint và test

```bash
ruff check .
ruff format --check .
pytest -v
```

### 5. Chạy API local

```bash
uvicorn spam_detection.api:app --host 0.0.0.0 --port 8000
```

Gọi thử (Swagger UI tại http://localhost:8000/docs):

```bash
curl http://localhost:8000/health
# {"status":"ok","model_name":"logreg"}

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "WINNER!! Claim your free prize now"}'
# {"label":"spam","spam_probability":0.9705,"model_name":"logreg","latency_ms":...}

curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["WINNER!! Claim your free prize now", "Are we still meeting for lunch?"]}'
# {"predictions":[{"label":"spam","spam_probability":0.9705},{"label":"ham","spam_probability":0.0075}],"model_name":"logreg","latency_ms":...}
```

PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body '{"text": "Are we still meeting for lunch?"}'
```

Input rỗng (`{"text": ""}`) trả về **422**.

### 6. Build và chạy Docker

Image copy model từ `models/`, vì vậy **phải train (bước 3) trước khi build**:

```bash
python -m spam_detection.train
docker build -t sms-spam-api .
docker run --rm -p 8000:8000 sms-spam-api
```

Train bên trong container (không cần Python local) – ghi model ra thư mục `models/` trên máy host, sau đó build lại image:

```bash
docker run --rm -v "$(pwd)/models:/app/models" -v "$(pwd)/data:/app/data" -v "$(pwd)/reports:/app/reports" sms-spam-api python -m spam_detection.train
```

PowerShell (Windows): thay `$(pwd)` bằng `${PWD}`.

### 7. Giám sát (Prometheus + Grafana), Drift Detection & DVC

Khởi chạy trọn bộ **API (`:8000`) + Prometheus (`:9090`) + Grafana (`:3000`, `admin/admin`)**:

```bash
docker compose up -d --build
```

Kiểm tra các endpoint giám sát và phát hiện trôi dữ liệu (KS-test + Chi-square trên metadata ẩn danh `logs/requests.jsonl`):

```bash
curl http://localhost:8000/model       # thông tin model + registry/production.json
curl http://localhost:8000/metrics     # chỉ số Prometheus
python -m spam_detection.drift         # sinh reports/drift_latest.json
curl http://localhost:8000/drift       # xem kết quả drift qua API
```

Tái lập pipeline bằng DVC (tùy chọn, cần `pip install dvc`):

```bash
dvc repro
```

> Đã kiểm chứng: Promotion Gate chặn thành công candidate kém hơn (`C=1.0, max_features=3000`, F1 = 0.9004 < 0.9437) và giữ nguyên bản production; train trong container (Python 3.11) khớp tuyệt đối các chỉ số phân loại (F1 = 0.9437, Confusion Matrix `[[965, 1], [15, 134]]`) với máy local.

---

## Cấu trúc thư mục

```
.
├── .github/workflows/ci.yaml     # CI 2 job: test (ruff, pytest, compose, train, summary) -> docker
├── .pre-commit-config.yaml       # ruff (lint + format) + hook cơ bản
├── .env.example                  # mẫu biến môi trường tùy chọn (MODEL_PATH, REQUEST_LOG_PATH, WANDB_API_KEY)
├── .gitignore / .dockerignore / .dvcignore
├── CONTRIBUTING.md               # quy trình nhánh, PR, commit
├── WORKLOG_TODO.md               # danh sách việc cần làm & quy tắc cập nhật báo cáo
├── dvc.yaml                      # định nghĩa 2 stage pipeline DVC (download -> train)
├── docker-compose.yml            # chạy trọn bộ API (:8000) + Prometheus (:9090) + Grafana (:3000)
├── monitoring/                   # cấu hình Prometheus & Grafana dashboard
├── works/                        # phân công công việc từng thành viên
├── conf/config.yaml              # toàn bộ siêu tham số (Hydra)
├── data/                         # dữ liệu thô (không commit)
├── models/                       # model.joblib, candidates/, registry/production.json (không commit)
├── reports/                      # metrics.json, metrics_history.csv, confusion_matrix_*.csv, evaluation_report.md, project_report.md
├── Dockerfile
├── environment.yaml              # conda, Python 3.11
├── requirements.txt              # dependency pin version
├── pyproject.toml                # package (src-layout), cấu hình ruff & pytest
├── src/spam_detection/
│   ├── __init__.py
│   ├── data.py                   # tải, đọc, chia train/test (stratify 80/20)
│   ├── model.py                  # pipeline TF-IDF + LogReg / NB
│   ├── evaluate.py               # metrics, threshold_sweep, xuất evaluation_report.md
│   ├── registry.py               # model registry dạng file (ghi nguyên tử production.json)
│   ├── promote.py                # promotion gate chặn hồi quy chất lượng
│   ├── drift.py                  # phát hiện data & label drift ẩn danh (KS + Chi-square)
│   ├── train.py                  # entry point Hydra, quét ngưỡng, chạy promotion gate
│   └── api.py                    # FastAPI: /health, /model, /predict, /predict/batch, /metrics, /drift
└── tests/
    ├── conftest.py
    ├── test_data.py
    ├── test_model.py
    ├── test_train.py
    ├── test_registry_promote.py
    ├── test_drift.py
    └── test_api.py
```

## Trạng thái CI

Workflow `CI` (`.github/workflows/ci.yaml`) chạy tự động khi push hoặc mở pull request vào nhánh `main` với 2 job `test` và `docker`. Trạng thái và bảng kết quả `evaluation_report.md` hiển thị trực tiếp ở tab **Actions** (Job Summary), đồng thời upload artifact `reports` và `model`.
