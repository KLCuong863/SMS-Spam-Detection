# Báo Cáo Tổng Hợp Dự Án: SMS Spam Detection – MLOps (IT5414)

> **Tài liệu sống (Living Report):** Báo cáo này tổng hợp toàn bộ kiến trúc, công nghệ, mô hình, siêu tham số, dữ liệu kiểm thử, kết quả thực nghiệm và nhận xét kỹ thuật của dự án.
> **Quy tắc bảo trì:** Mọi thay đổi về source code, cấu hình (`conf/config.yaml`), bộ test, CI/Docker hoặc mỗi lần chạy lại huấn luyện (`python -m spam_detection.train`) đều **phải cập nhật lại báo cáo này** theo hướng dẫn trong [WORKLOG_TODO.md](../WORKLOG_TODO.md).

- **Cập nhật lần cuối:** 2026-12-18 (11:40 GMT+7)
- **Nhánh / Commit đối chiếu:** `feat/cuong-env` (trên nền `fd97801` + hoàn thiện Mức 1 đã kiểm chứng Docker) — `origin/main` đang ở `d2facb1`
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
| **Hoàn thiện Mức 1 (đối chiếu chuẩn MLOps):** `feat/cuong-env` | *(đẩy lên `origin/feat/cuong-env`)* | Sửa bug rewrite lặp trong `_append_history()` + `lineterminator="\n"` + thêm `tests/test_train.py`; nâng cấp `api.py` thêm `latency_ms` & `POST /predict/batch` (1–256 tin, validate 422); thêm CI Job Summary (`$GITHUB_STEP_SUMMARY`) & smoke test `/predict/batch`; thêm `.env.example`; nâng cấp câu từ & sơ đồ Mermaid tô màu trong `README.md`, đồng bộ `works/nguyentacchung.md`; kiểm chứng đầy đủ Docker build & 6/6 API smoke test | Đã kiểm chứng đầy đủ (local + Docker) |

---

## 3. Kiến Trúc Hệ Thống & Quy Trình MLOps

### 3.1 Sơ đồ luồng dữ liệu & CI/CD

```mermaid
flowchart LR
    UCI[("UCI SMS Archive (.zip)<br/>5,574 SMS")] --> DATA["data.py<br/>download · load · split 80/20"]
    CFG["conf/config.yaml<br/>Hydra"] --> TRAIN
    DATA --> TRAIN["train.py<br/>Pipeline(TF-IDF -> LogReg / NB)"]
    TRAIN --> EVAL["evaluate.py<br/>F1 · ROC-AUC · PR-AUC · LogLoss · CM"]
    EVAL --> REP["reports/<br/>JSON · CSV · Markdown"]
    TRAIN --> ART[("models/model.joblib<br/>{pipeline, model_name, threshold}")]
    ART --> API["api.py (FastAPI lifespan)<br/>/health · /predict · /predict/batch"]
    API --> DOC["Dockerfile :8000<br/>python:3.11-slim"]
    CI["GitHub Actions CI"] -.-> |"Job 1: test (summary + model) -> Job 2: docker"| DOC

    classDef data fill:#E3F2FD,stroke:#1565C0,color:#0D47A1
    classDef cfg fill:#FFFDE7,stroke:#F9A825,color:#5D4037
    classDef train fill:#F3E5F5,stroke:#6A1B9A,color:#4A148C
    classDef serve fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20
    classDef ci fill:#FFF3E0,stroke:#E65100,color:#BF360C
    class UCI,DATA data
    class CFG cfg
    class TRAIN,EVAL,REP,ART train
    class API,DOC serve
    class CI ci
```

### 3.2 Hợp đồng giao diện giữa các module (`src/spam_detection/`)

| Module | Hàm / Endpoint chính | Đầu vào → Đầu ra |
|---|---|---|
| `data.py` | `download(raw_dir)` / `load_data(path)` / `split(df, test_size, seed)` | Tải giải nén `SMSSpamCollection` → DataFrame `(label, text)` 5.574 dòng → `(train_df, test_df)` stratified |
| `model.py` | `build_pipeline(name, cfg)` | `name ∈ {"logreg", "naive_bayes"}` → `sklearn.Pipeline([("tfidf", TfidfVectorizer), ("clf", ...)])` |
| `evaluate.py` | `evaluate(y_true, y_pred, y_proba=None)` / `save_evaluation_report(summary, path)` | Dict 9 trường (`precision`, `recall`, `f1`, `specificity`, `accuracy`, `roc_auc`, `pr_auc`, `log_loss`, `confusion_matrix`) / Xuất file Markdown |
| `train.py` | `@hydra.main(config_path="../../conf", config_name="config")` | Huấn luyện cả 2 model, xuất toàn bộ báo cáo vào `reports/` (`_append_history` chuẩn LF), lưu `models/model.joblib` cho `train.serve_model` |
| `api.py` | `GET /health`, `POST /predict`, `POST /predict/batch` | `/health` → `{"status": "ok", "model_name"}`; `/predict` → `{"label", "spam_probability" (4 số), "model_name", "latency_ms"}`; `/predict/batch` (1–256 tin) → `{"predictions": [...], "model_name", "latency_ms"}` |

---

## 4. Công Nghệ, Framework & Phiên Bản Sử Dụng

| Nhóm | Công nghệ / Thư viện | Phiên bản (Pinned) | Vai trò cụ thể |
|---|---|---|---|
| **Ngôn ngữ & Môi trường** | Python / conda / venv | Python 3.11 (target: `environment.yaml`, Docker, CI); Python 3.12.2 (local `.venv`) | Cô lập môi trường chạy, không yêu cầu GPU |
| **Xử lý dữ liệu & ML** | `numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib` | `1.26.4`, `2.2.3`, `1.14.1`, `1.5.2`, `1.4.2` | Đọc dữ liệu, chia stratified, vector hóa TF-IDF, huấn luyện & đánh giá, lưu/nạp artifact |
| **Quản lý cấu hình** | `hydra-core`, `omegaconf` | `1.3.2`, `2.3.0` | Tách toàn bộ siêu tham số ra `conf/config.yaml`, hỗ trợ override từ CLI và lưu log config từng lần chạy trong `outputs/` |
| **Phục vụ mô hình (Serving)** | `fastapi`, `pydantic`, `uvicorn` | `0.115.6`, `2.10.4`, `0.32.1` | REST API chuẩn OpenAPI (`/docs`), kiểm tra schema input/output (422 khi lỗi), lifespan nạp model một lần |
| **Kiểm thử & Chất lượng code** | `pytest`, `httpx`, `ruff`, `pre-commit` | `8.3.4`, `0.28.1`, `0.8.4`, `4.0.1` | Test đơn vị + API `TestClient`, lint/format chuẩn PEP8 (line-length 100), hook kiểm tra tự động trước commit |
| **Đóng gói & CI/CD** | Docker (`python:3.11-slim`), GitHub Actions | Docker 28.3.0 (local), Actions v4/v5 | Tận dụng layer cache cho dependency, CI 2 job (`test` → `docker`) kèm smoke test container |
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

### 5.2 Dữ liệu kiểm thử tự động (`tests/`)
- **`small_df` (fixture tổng hợp trong `tests/conftest.py`):** 100 mẫu (85 `ham`, 15 `spam` — tỷ lệ spam 15%), chứa từ khóa đặc trưng (`free`, `prize`, `call now`) và tin nhắn thường ngày. Giúp 15/18 unit & API test chạy trong **~1,1 giây** mà không phụ thuộc file UCI hay mạng.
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

### 7.1 So sánh mô hình trên tập test chuẩn (1.115 mẫu, seed = 42, threshold = 0.5)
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

### 7.3 Thử nghiệm thay đổi siêu tham số qua Hydra CLI
*(Ghi nhận từ `reports/metrics_history.csv`, chạy với `models.logreg.C=1.0 features.max_features=3000 train.serve_model=naive_bayes`)*

| Cấu hình | Mô hình | Precision (spam) | Recall (spam) | F1 (spam) | Accuracy |
|---|---|---:|---:|---:|---:|
| Mặc định (`C=10.0`, `max_features=5000`) | `logreg` | 0.9926 | 0.8993 | **0.9437** | 0.9857 |
| Override (`C=1.0`, `max_features=3000`) | `logreg` | 1.0000 | 0.8188 | 0.9004 | 0.9758 |
| Mặc định (`alpha=0.1`, `max_features=5000`) | `naive_bayes` | 0.9779 | 0.8926 | 0.9333 | 0.9830 |
| Override (`alpha=0.1`, `max_features=3000`) | `naive_bayes` | 0.9852 | 0.8926 | **0.9366** | 0.9839 |

### 7.4 Kết quả kiểm thử kỹ thuật, API & Docker

| Hạng mục kiểm chứng | Lệnh thực thi | Trạng thái | Kết quả quan sát thực tế |
|---|---|---|---|
| Lint & Format | `ruff check .` & `ruff format --check .` | **PASS** | 0 lỗi, 11 file đúng chuẩn |
| Pre-commit hooks | `pre-commit run --all-files` | **PASS** | 6/6 hook pass: whitespace, EOF, yaml (gồm `ci.yaml` mới), large-files, ruff, ruff-format |
| Bộ test đầy đủ | `pytest -v` | **PASS** | **27 passed**, 0 failed trong 1.98s (gồm `test_train.py`, `latency_ms` & 7 ca `POST /predict/batch`; 1 warning deprecation từ `starlette`) |
| Bộ test nhanh (không cần UCI) | `pytest -v -m "not slow"` | **PASS** | Đã xác nhận cô lập hoàn toàn bằng `small_df` và `tmp_path` |
| Docker build | `docker build -t sms-spam-api .` | **PASS** | Build sạch trong 20s trên `python:3.11-slim` (tận dụng layer cache `requirements.txt`) |
| Container API & Batch smoke tests | `/health`, `/predict` (spam/ham/empty), `/predict/batch` (valid/empty) | **PASS** | 6/6 kiểm tra pass: `/health` 200 (`logreg`), spam 200 (`0.9705`, `3.83 ms`), ham 200 (`0.0075`, `0.90 ms`), batch 2 tin 200 (`0.97 ms`), empty & batch rỗng `422`; log container không chứa text SMS |
| Tái lập xuyên môi trường | Train trong Docker (Python 3.11 Linux) vs local (Python 3.12 Windows) | **PASS** | Nhãn dự đoán, Confusion Matrix (`[[965, 1], [15, 134]]`), Precision (`0.9926`), Recall (`0.8993`), F1 (`0.9437`) và Specificity (`0.9990`) **khớp tuyệt đối**; các chỉ số xác suất liên tục (ROC-AUC/PR-AUC/Log Loss) sai khác rất nhỏ (< 0.002) do thư viện số học khác nền tảng OS/Python |
| Môi trường Conda | `conda env create -f environment.yaml` | **UNTESTED** | Máy phát triển chưa cài `conda` |
| GitHub Actions CI cho bản Mức 1 | Workflow `CI` (`test` + Job Summary → `docker`) | **PENDING** | Chạy tự động ngay sau khi mở PR `feat/cuong-env` → `main` |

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
3. **Phạm vi vòng đời MLOps (Mức 1 đã hoàn thiện vs Mức 2 dự kiến mở rộng):** Dự án hiện đáp ứng chắc **MLOps Level 1** (reproducible training, Hydra config, 27 tests, pre-commit, Docker serving `/predict` & `/predict/batch`, CI 2 job kèm Job Summary). Các hạng mục **MLOps Level 2** như Model Registry + Promotion Gate, Prometheus `/metrics` + Grafana, phát hiện Data/Label Drift (KS-test/Chi-square) và `dvc.yaml` đã được lên lộ trình mở rộng ở `WORKLOG_TODO.md`.
4. **Chưa kiểm thử `conda` local và CI trên remote cho bản Mức 1:** Cần kiểm chứng `conda env create -f environment.yaml` trên máy có `conda` và quan sát CI xanh khi mở PR `feat/cuong-env` → `main`.

---

## 9. Lịch Sử Cập Nhật Báo Cáo

| Ngày | Commit đối chiếu | Tóm tắt cập nhật |
|---|---|---|
| 2026-12-18 (01:12) | `fd97801` (`feat/huy-test-ci`) | Khởi tạo báo cáo tổng hợp đầu tiên đầy đủ kiến trúc, công nghệ, 8 metric đánh giá, confusion matrix, kết quả override Hydra, kiểm thử API/Docker và nhận xét chuyên sâu. |
| 2026-12-18 (11:40) | `feat/cuong-env` (Mức 1) | Hoàn thiện Mức 1 (`_append_history` + `test_train.py`, `latency_ms` & `/predict/batch`, CI Job Summary, `.env.example`, Mermaid tô màu); xác nhận 27/27 pytest, 6/6 pre-commit, Docker build + 6/6 container API smoke tests & in-container train. |
