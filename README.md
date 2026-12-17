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

Dự án xây dựng một **pipeline tự động** để huấn luyện, kiểm thử, đóng gói và phục vụ (serving) mô hình phân loại tin nhắn SMS thành `ham` (bình thường) hoặc `spam`. Mọi bước từ tải dữ liệu, chia train/test, huấn luyện, đánh giá đến build Docker image đều được cấu hình hóa và chạy lại được bằng một lệnh, đồng thời được kiểm tra tự động trên CI mỗi lần push/pull request. Nhóm **ưu tiên quy trình tái lập (reproducibility)** – cố định seed, pin version thư viện, tách config khỏi code – hơn là tối ưu độ chính xác. Mô hình cuối cùng được phục vụ qua REST API (`POST /predict`) đóng gói trong Docker để có thể triển khai ở bất kỳ môi trường nào.

## B. Framework và cách tích hợp

| Framework | Vai trò cụ thể trong dự án |
|-----------|----------------------------|
| **scikit-learn** | Xây dựng `Pipeline(TfidfVectorizer → LogisticRegression / MultinomialNB)` trong `model.py`; chia dữ liệu stratified (`train_test_split`) trong `data.py`; tính precision/recall/F1/confusion matrix trong `evaluate.py`. Pipeline đảm bảo TF-IDF chỉ được `fit` trên tập train. |
| **Hydra + OmegaConf** | `train.py` dùng `@hydra.main` đọc `conf/config.yaml`. Toàn bộ siêu tham số (seed, test_size, max_features, ngram_range, C, alpha, threshold) nằm trong config và có thể override từ CLI, ví dụ `python -m spam_detection.train models.logreg.C=1.0`. Mỗi lần chạy, Hydra lưu config đã dùng vào `outputs/<ngày>/<giờ>/.hydra/`. |
| **joblib** | Lưu artifact `{pipeline, model_name, threshold}` vào `models/model.joblib`, được API và Docker image nạp lại. |
| **FastAPI + uvicorn + Pydantic** | `api.py` cung cấp `GET /health` và `POST /predict`. Pydantic validate input (chuỗi rỗng / chỉ khoảng trắng / thiếu trường → 422) và định nghĩa schema output (`label`, `spam_probability`, `model_name`). uvicorn là ASGI server chạy API trong Docker. |
| **pytest (+ httpx/TestClient)** | `tests/` kiểm tra dữ liệu (số dòng, nhãn, stratify), mô hình (fit/predict/predict_proba) và API (status code, schema JSON, input lỗi). |
| **ruff + pre-commit** | ruff lint + format code (cấu hình trong `pyproject.toml`); pre-commit chạy ruff và các hook cơ bản (trailing-whitespace, end-of-file-fixer, check-yaml) trước mỗi commit. |
| **Docker** | `Dockerfile` (base `python:3.11-slim`) cài dependency trước để tận dụng layer cache, sau đó copy code + model đã train, chạy uvicorn ở cổng 8000. |
| **GitHub Actions** | `.github/workflows/ci.yaml` chạy khi push/PR vào `main`: cài dependency → `ruff check` + `ruff format --check` → tải dữ liệu → `pytest` → train → upload `reports/` → build Docker image → smoke test container. |
| **conda** | `environment.yaml` tạo môi trường Python 3.11; dependency được pin version trong `requirements.txt`. |
| **Weights & Biases (tùy chọn)** | Nếu đặt `wandb.enabled=true`, có biến môi trường `WANDB_API_KEY` và đã `pip install wandb`, metrics được log lên W&B. Nếu không, metrics luôn được ghi ra file trong `reports/` (`metrics.json`, `metrics_history.csv`, `confusion_matrix_*.csv`). |

```mermaid
flowchart LR
    A["UCI zip"] --> B["data.py: download, load, split 80/20"]
    C["conf/config.yaml (Hydra)"] --> D
    B --> D["train.py: TF-IDF + LogReg / NB"]
    D --> E["reports/ (metrics, confusion matrix)"]
    D --> F["models/model.joblib"]
    F --> G["api.py (FastAPI)"]
    G --> H["Docker image :8000"]
    I["GitHub Actions"] -.-> |"ruff, pytest, train, docker build"| H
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

Kết quả từ lần chạy `python -m spam_detection.train` (xem `reports/metrics.json`):

| Mô hình | Precision (spam) | Recall (spam) | **F1 (spam)** | Accuracy (tham khảo) |
|---------|------------------|---------------|---------------|----------------------|
| TF-IDF + Logistic Regression | 0.9926 | 0.8993 | **0.9437** | 0.9857 |
| TF-IDF + Multinomial NB | 0.9779 | 0.8926 | **0.9333** | 0.9830 |

Confusion matrix (hàng = nhãn thật, cột = dự đoán):

| Logistic Regression | pred_ham | pred_spam | | Naive Bayes | pred_ham | pred_spam |
|---|---|---|---|---|---|---|
| **true_ham** | 965 | 1 | | **true_ham** | 963 | 3 |
| **true_spam** | 15 | 134 | | **true_spam** | 16 | 133 |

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

Đầu ra: `models/model.joblib`, `reports/metrics.json`, `reports/metrics_history.csv`, `reports/confusion_matrix_<model>.csv`.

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
# {"label":"spam","spam_probability":0.9705,"model_name":"logreg"}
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

> Đã kiểm chứng: train trong container (Python 3.11) cho metric giống hệt khi train local, nhờ seed và version thư viện được cố định.

---

## Cấu trúc thư mục

```
.
├── .github/workflows/ci.yaml     # CI: ruff, pytest, train, docker build + smoke test
├── .pre-commit-config.yaml       # ruff (lint + format) + hook cơ bản
├── .gitignore / .dockerignore
├── CONTRIBUTING.md               # quy trình nhánh, PR, commit
├── works/                        # phân công công việc từng thành viên
├── conf/config.yaml              # toàn bộ siêu tham số (Hydra)
├── data/                         # dữ liệu thô (không commit)
├── models/                       # model.joblib sau khi train (không commit)
├── reports/                      # metrics.json, metrics_history.csv, confusion_matrix_*.csv
├── Dockerfile
├── environment.yaml              # conda, Python 3.11
├── requirements.txt              # dependency pin version
├── pyproject.toml                # package (src-layout), cấu hình ruff & pytest
├── src/spam_detection/
│   ├── __init__.py
│   ├── data.py                   # tải, đọc, chia train/test (stratify 80/20)
│   ├── model.py                  # pipeline TF-IDF + LogReg / NB
│   ├── train.py                  # entry point Hydra, log metrics, lưu model
│   ├── evaluate.py               # precision, recall, F1, confusion matrix
│   └── api.py                    # FastAPI: GET /health, POST /predict
└── tests/
    ├── conftest.py
    ├── test_data.py
    ├── test_model.py
    └── test_api.py
```

## Trạng thái CI

Workflow `CI` (`.github/workflows/ci.yaml`) chạy tự động khi push hoặc mở pull request vào nhánh `main`. Trạng thái xem ở tab **Actions** của repo. Kết quả train trên CI được upload thành artifact `reports`.
