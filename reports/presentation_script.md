# Kịch Bản Thuyết Trình Dự Án: SMS Spam & Smishing Detection – MLOps (IT5414)

- **Phiên bản trình bày:** `v0.2.0` — Phân loại **3 lớp** (`ham` / `spam` / `smishing`), đa nguồn tự động, tiền xử lý 2 tầng, chia 3 tập `train/val/test`, Promotion Gate đa tiêu chí & `POST /reload`.
- **Thời lượng dự kiến:** 10 – 12 phút (trình bày + demo trực tiếp 2 phút) + 3 – 5 phút Q&A.
- **Định hướng trọng tâm:** Nhấn mạnh **vòng đời Pipeline MLOps 6 bước tự động, tái lập được và kiểm chứng được** trên CPU — đúng tinh thần môn IT5414.

---

## 1. Phân Bổ Thời Gian & Thứ Tự Trình Bày (4 Thành Viên)

| Thứ tự | Thành viên | Thời lượng | Slide phụ trách | Nội dung nói chính |
|---|---|---:|---|---|
| **1** | **Khổng Lê Cường** (20260095E) | ~2 phút | Slide 1 – 3 | Mở đầu, giới thiệu nhóm, bài toán 3 lớp (`ham/spam/smishing`), kiến trúc Pipeline 6 bước khép kín, quản lý môi trường (`environment.yaml`, `requirements.txt`), `pre-commit`/`ruff` |
| **2** | **Ngô Việt Bắc** (20260102E) | ~3 phút | Slide 4 – 6 | Đa nguồn UCI + Mendeley (SHA-256) + auto-ingest `data/incoming/`, **tiền xử lý 2 tầng `preprocess.py`** (`0% overlap`, `TextPreprocessor` trong `sklearn.Pipeline`), chia 3 tập `70/15/15`, chọn ngưỡng trên `val` (`0.60`), kết quả **`Macro-F1 = 0.9647`**, **Learning Curve** & **Promotion Gate đa tiêu chí** |
| **3** | **Nguyễn Thế Anh** (20260266E) | ~2,5 phút | Slide 7 – 8 | FastAPI 3 lớp (`lifespan`, `POST /reload` nạp nóng, `/predict`, `/predict/batch`, `/model`, `/metrics`, `/drift`), log ẩn danh **0% raw SMS**, `Dockerfile` + `docker-compose.yml` (Prometheus + Grafana), **Demo gọi API trực tiếp** |
| **4** | **Hà Ngọc Huy** (20260084E) | ~2,5 phút | Slide 9 – 10 | Bộ **50 bài test** (`48` fast offline 1,44s + `test_preprocess.py` + `POST /reload` + privacy), **Drift Detection 3 lớp** (KS + Chi-square), báo cáo `evaluation_report.md` tự động lên **CI Job Summary**, CI 2 job (`test` → `docker` 7 API smoke) & `dvc.yaml` 3 stage |
| **Kết** | **Khổng Lê Cường** (20260095E) | ~1 phút | Slide 11 | Tổng kết thành quả v0.2.0, hạn chế trung thực, hướng phát triển & mời Q&A |

---

## 2. Kịch Bản Chi Tiết Từng Slide & Lời Thoại

---

### PHẦN 1: MỞ ĐẦU, KIẾN TRÚC PIPELINE & MÔI TRƯỜNG — **Khổng Lê Cường** (~2 phút)

#### Slide 1: Tiêu đề & Giới thiệu nhóm
- **Trên slide:** Tên đề tài *SMS Spam & Smishing Detection (3 lớp) – End-to-End MLOps Pipeline (IT5414)*, bảng 4 thành viên + MSSV + vai trò, link GitHub (`KLCuong863/SMS-Spam-Detection`).
- **Lời thoại gợi ý:**
  > "Em chào thầy và các bạn. Nhóm em gồm 4 thành viên: em là Khổng Lê Cường, cùng các bạn Ngô Việt Bắc, Nguyễn Thế Anh và Hà Ngọc Huy, xin trình bày dự án **Hệ thống MLOps Phát hiện tin nhắn SMS Spam & Smishing (3 lớp: `ham`, `spam`, `smishing`)**.
  >
  > Trọng tâm của nhóm là xây dựng một **vòng đời pipeline MLOps 6 bước tự động, tái lập được và kiểm chứng được hoàn toàn trên CPU** — từ tự động nạp dữ liệu đa nguồn, tiền xử lý 2 tầng, huấn luyện, chọn ngưỡng độc lập trên tập validation, kiểm duyệt Promotion Gate, đóng gói Docker, nạp nóng không downtime đến giám sát trôi dữ liệu và CI/CD."

#### Slide 2: Kiến trúc Pipeline MLOps 6 bước khép kín
- **Trên slide:** Sơ đồ Pipeline 6 bước (Nạp & Làm sạch → Huấn luyện 3 lớp & Chọn ngưỡng Val → Promotion Gate đa tiêu chí → Atomic Registry → Serving API + `POST /reload` → Giám sát & Drift 3 lớp + vòng lặp `data/incoming/`), 2 lớp hỗ trợ bên dưới (Hydra/DVC 3 stage & CI/CD 2 Job).
- **Lời thoại gợi ý:**
  > "Trên màn hình là toàn bộ luồng vận hành khép kín của hệ thống. Mã nguồn tổ chức theo `src`-layout (`src/spam_detection/`) gồm 9 module trách nhiệm rõ ràng (`data`, `preprocess`, `model`, `evaluate`, `registry`, `promote`, `drift`, `train`, `api`). Khi phát hiện trôi dữ liệu, kỹ sư chỉ cần thả dữ liệu mới vào thư mục `data/incoming/`, chạy lại huấn luyện — hệ thống tự làm sạch, qua Promotion Gate rồi gọi `POST /reload` cập nhật ngay trên API đang chạy."

#### Slide 3: Quản lý môi trường & Chuẩn hóa chất lượng mã
- **Trên slide:** `environment.yaml` (Python 3.11), `requirements.txt` (pinned), `.pre-commit-config.yaml` (6 hook), `.gitignore` (loại `data/`, `models/`, `outputs/`, `logs/`, `.env`).
- **Lời thoại gợi ý:**
  > "Để đảm bảo tính tái lập xuyên môi trường, nhóm pin toàn bộ phiên bản thư viện trong `requirements.txt`, khai báo `environment.yaml` Python 3.11, dùng `ruff` và 6 hook `pre-commit` tự động kiểm tra mã và YAML trước mỗi commit. Dữ liệu thô, artifact model và file bí mật đều bị loại trừ trong `.gitignore`.
  >
  > Tiếp theo, em mời bạn **Bắc** trình bày về đa nguồn dữ liệu, tiền xử lý 2 tầng và kết quả huấn luyện 3 lớp."

---

### PHẦN 2: ĐA NGUỒN DỮ LIỆU, TIỀN XỬ LÝ 2 TẦNG & HUẤN LUYỆN 3 LỚP — **Ngô Việt Bắc** (~3 phút)

#### Slide 4: Đa nguồn dữ liệu, SHA-256 & Tiền xử lý 2 tầng (`data.py`, `preprocess.py`)
- **Trên slide:**
  - Hợp nhất **3 nguồn**: UCI (`5.574`) + Mendeley `Dataset_10191.csv` (`10.191`, xác thực **SHA-256**) + auto-scan `data/incoming/*.{csv,tsv,jsonl}`.
  - **Tầng 1 (Offline `clean_dataset`):** `15.765` dòng thô → loại **6.438 dòng trùng**, tinh chỉnh **196 dòng `uci:spam → smishing`**, loại **232 xung đột mơ hồ** → **9.095 tin duy nhất** (`4.888 ham`, `1.876 spam`, `2.331 smishing`), chia **70/15/15** (`6.366 / 1.364 / 1.365`, **0% overlap**).
  - **Tầng 2 (Online `TextPreprocessor` trong `sklearn.Pipeline`):** chuẩn hóa HTML/Unicode và các thực thể `__URL__`, `__EMAIL__`, `__PHONE__`, `__MONEY__`, `__NUM__`, `__PLACEHOLDER__` (khai thác đặc trưng `has_phone = 87,3%` ở `smishing` vs `0,16%` ở `ham`).
- **Lời thoại gợi ý:**
  > "Khi kiểm toán bộ Mendeley và UCI, nhóm phát hiện có tới 22% trùng lặp nội bộ và 47% trùng nguyên văn giữa hai nguồn. Vì vậy nhóm thiết kế **tiền xử lý 2 tầng**: Tầng 1 chạy offline trước khi chia tập để khử 6.438 dòng trùng, tinh chỉnh 196 nhãn `uci:spam` sang `smishing` và đảm bảo **0% overlap** giữa 3 tập `train / val / test` (70/15/15). Tầng 2 là `TextPreprocessor` chuẩn hóa URL, SĐT, tiền tệ và HTML được **đóng gói trực tiếp trong `sklearn.Pipeline`**, nhờ đó lúc FastAPI phục vụ chạy y hệt lúc train, triệt tiêu hoàn toàn *training–serving skew*."

#### Slide 5: Cấu hình Hydra, Chọn ngưỡng trên `val` & Promotion Gate đa tiêu chí
- **Trên slide:**
  - `conf/config.yaml`: `TF-IDF (8000, ngram [1,2], sublinear_tf)`, `logreg (C=10.0, class_weight=balanced)`, `naive_bayes (alpha=0.1)`.
  - Tự động chọn ngưỡng đe dọa `P(spam)+P(smishing)` **trên tập `val` (1.364 mẫu)** với điều kiện `ham_specificity >= 0.98` → chọn **`0.60`** (Ham FP giảm từ 12 xuống 3, Macro-F1 `0.9504`).
  - **Promotion Gate đa tiêu chí (`promote.py`):** yêu cầu đồng thời `macro_f1 >= prod + min_delta` **VÀ** `ham_specificity >= 0.95`; ghi nguyên tử qua `os.replace`.
- **Lời thoại gợi ý:**
  > "Toàn bộ tham số từ nguồn dữ liệu, cờ tiền xử lý đến siêu tham số mô hình đều tách ra `conf/config.yaml` quản lý bằng Hydra. Đặc biệt, ngưỡng quyết định `0.60` được chọn hoàn toàn tự động trên tập **Validation** (giữ tập Test hoàn toàn kín), và mọi mô hình trước khi thay thế production đều phải vượt qua **Promotion Gate đa tiêu chí** — chặn cả bản giảm `Macro-F1` lẫn bản làm tụt `Ham Specificity` dưới 95%."

#### Slide 6: Kết quả thực nghiệm 3 lớp & Đường cong học (Tập Test kín 1.365 mẫu)
- **Trên slide:** Bảng so sánh + Ma trận nhầm lẫn 3×3 từ `reports/evaluation_report.md`:

| Mô hình (Test 1.365 mẫu) | **Macro-F1** | Ham Spec. | Spam F1 | Smishing F1 | ROC-AUC OvR | PR-AUC | Log Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Prep + TF-IDF + LogReg** | **0.9647** | **0.9959** | **0.9397** | **0.9598** | **0.9939** | **0.9846** | **0.0975** |
| Prep + TF-IDF + Multinomial NB | 0.9511 | 0.9946 | 0.9181 | 0.9413 | 0.9896 | 0.9763 | 0.1580 |

  - **3×3 Confusion Matrix (`logreg`):** `ham`: **731/734** đúng (chỉ 3 FP); `spam`: **265/281** đúng; **`smishing`: 334/350 đúng và `0` tin lọt sang `ham`!**
  - **Learning Curve (`logreg`):** `25% → 0.9322`, `50% → 0.9456`, `75% → 0.9524`, `100% → 0.9647`.
- **Lời thoại gợi ý:**
  > "Trên tập test kín 1.365 mẫu không trùng lặp, **Logistic Regression** vượt trội Naive Bayes trên mọi thước đo với **Macro-F1 = 0.9647**, **PR-AUC = 0.9846** và **Log Loss = 0.0975**. Kết quả ấn tượng nhất là **Ham Specificity đạt 99,59%** (chỉ chặn nhầm 3/734 tin thật) đồng thời **0% tin lừa đảo `smishing` bị lọt sang `ham`** — 100% tin smishing đều bị chặn. Đường cong học tăng đều đến 100% tập train cho thấy cơ chế thả dữ liệu mới vào `data/incoming/` sẽ tiếp tục nâng chất lượng mô hình.
  >
  > Tiếp theo, em mời bạn **Thế Anh** trình bày phần Serving API 3 lớp, Hot-Reload, Docker Compose và Demo trực tiếp."

---

### PHẦN 3: SERVING API 3 LỚP, HOT-RELOAD, DOCKER & DEMO — **Nguyễn Thế Anh** (~2,5 phút)

#### Slide 7: FastAPI 3 lớp, Hot-Reload & Giám sát Prometheus (`api.py`)
- **Trên slide:**
  - `lifespan`: nạp `models/model.joblib` (**461,4 KB**) 1 lần lúc khởi động (fail-fast `RuntimeError` nếu thiếu).
  - **7 endpoint:** `GET /health` (trả đủ 3 nhãn), `GET /model` (kèm SHA-256 `data_fingerprint`), **`POST /reload`** (nạp nóng model mới không cần restart container), `POST /predict` (p50 **3,56 ms**), `POST /predict/batch` (Batch 50 đạt **~2.655 tin/s**), `GET /metrics` (5 series Prometheus), `GET /drift`.
  - **Bảo mật tuyệt đối:** `logs/requests.jsonl` chỉ lưu 5 đặc trưng số ẩn danh + nhãn dự đoán (**0% raw SMS**).
- **Lời thoại gợi ý:**
  > "Ở tầng phục vụ, nhóm nâng cấp FastAPI lên **7 endpoint** trả đầy đủ nhãn 3 lớp `ham/spam/smishing`, xác suất từng lớp và `threat_probability`. Điểm mới quan trọng là **`POST /reload`**: sau khi Promotion Gate cập nhật nguyên tử `model.joblib`, API nạp nóng ngay phiên bản mới mà không cần khởi động lại container. Về tốc độ, dù chạy trọn `TextPreprocessor` + TF-IDF 8.000 chiều trên CPU, Online `/predict` chỉ mất **3,56 ms** còn Batch 50 đạt **2.655 tin/giây**. Mọi log ghi xuống đều ẩn danh 100%, tuyệt đối không lưu nội dung tin nhắn người dùng."

#### Slide 8: Docker Compose & Demo Trực Tiếp
- **Trên slide:** `Dockerfile` (`python:3.11-slim`, tận dụng pip cache) + `docker-compose.yml` (`api :8000` + `prometheus :9090` + `grafana :3000`, dashboard 5 panel với *Threat Ratio*).
- **Thao tác Demo trực tiếp (60–90 giây):**
  ```powershell
  # Chuẩn bị trước giờ thuyết trình:
  docker run --rm -d --name demo-api -p 8000:8000 -v "${PWD}/logs:/app/logs" -v "${PWD}/reports:/app/reports" sms-spam-api

  # Gọi thử trực tiếp trên PowerShell (hoặc Swagger UI http://localhost:8000/docs):
  Invoke-RestMethod http://localhost:8000/model
  Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body '{"text": "Hey are we still meeting for lunch at noon?"}'
  Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body '{"text": "WINNER! Free ringtone voucher reply WIN to 85069"}'
  Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body '{"text": "URGENT! Your mobile won a 2000 pound bonus prize. Call 09066362231 NOW or visit http://www.e-tlp.co.uk/expressoffer"}'
  Invoke-RestMethod -Method Post -Uri http://localhost:8000/reload
  (Invoke-WebRequest http://localhost:8000/metrics).Content -split "`n" | Select-String "^sms_" | Select-Object -First 8
  ```
  > "Tiếp theo, em mời bạn **Huy** trình bày bộ 50 bài kiểm thử, Drift Detection 3 lớp và CI/CD."

---

### PHẦN 4: KIỂM THỬ 50 TESTS, DRIFT 3 LỚP & CI/CD — **Hà Ngọc Huy** (~2,5 phút)

#### Slide 9: Bộ 50 bài test tự động, Độ phủ mã `78,1%` & Drift Detection 3 lớp (`tests/`, `drift.py`)
- **Trên slide:**
  - **50 tests across 7 files** (`pytest -v` chạy **~2,35s**, 48 fast offline tests chạy **1,44s**); **tổng độ phủ mã đo thực tế đạt `78,1%`** (`api.py` **98,4%**, `preprocess.py` **96,5%**, `evaluate.py` **95,0%**, `model.py` **92,0%**, `registry.py` **88,4%**, `drift.py` **82,8%**).
  - **Khóa lỗi thực tế bằng regression test:** phát hiện và sửa lỗi ẩn `sklearn.metrics.log_loss` tự sắp xếp nhãn chuỗi theo bảng chữ cái (`1,9191 → 0,0975`), lỗi `OmegaConf` `${now:...}` ngoài Hydra CLI và lỗi CRLF trong `metrics_history.csv`.
  - **Drift Detection 3 lớp (`drift.py`):** KS 2 mẫu trên 5 đặc trưng ẩn danh + Chi-square trên phân phối 3 lớp `ham/spam/smishing` (Test thường: `0/5` drift, `p=0,9993` — **0% báo động giả** vs Smishing Surge: `5/5` drift, `digit_ratio` tăng >2×, `has_url` tăng >5×, `D_KS = 0,25–0,44`, `p<0,0001`).
- **Lời thoại gợi ý:**
  > "Để kiểm chứng toàn diện pipeline 3 lớp, nhóm xây dựng **50 bài test tự động** trong 7 file test đạt tổng độ phủ **`78,1%`** — trong đó riêng `api.py` phủ **98,4%** và `preprocess.py` phủ **96,5%**; 48 test nhanh chạy hoàn toàn offline chỉ mất **1,44 giây**. Đặc biệt, nhờ đối chiếu báo cáo và viết test hồi quy, nhóm đã bắt sống một lỗi ẩn rất nguy hiểm của `sklearn.metrics.log_loss` làm tráo cột xác suất `spam`/`smishing` khiến Log Loss vọt lên `1,92` trước khi sửa về `0,0975`. Bên cạnh đó, module `drift.py` kiểm định song song KS 2 mẫu và Chi-square 3 lớp trên log ẩn danh — ghi nhận 0% báo động giả trên dữ liệu thường và bắt chính xác 5/5 đặc trưng khi bùng phát smishing."

#### Slide 10: Pipeline CI/CD 2 Job + Job Summary & DVC 3 Stage
- **Trên slide:**
  - `.github/workflows/ci.yaml`:
    - **Job 1 (`test`):** `ruff` → `data.py` → `preprocess.py` → `pytest -v` (50 tests) → `docker compose config -q` → `train.py` → đẩy `evaluation_report.md` lên **GitHub Job Summary** → upload artifact `reports` & `model`.
    - **Job 2 (`docker`, `needs: test`):** tải artifact `model` (**không train lại**) → `docker build` → smoke test đủ **7 endpoint** (kể cả `POST /reload`).
  - `dvc.yaml`: khai báo chuẩn **3 stage** `download → preprocess → train`.
- **Lời thoại gợi ý:**
  > "Toàn bộ chuỗi lệnh được tự động hóa trên GitHub Actions với 2 job tách biệt và quyền tối thiểu `contents: read`. Job `test` chạy từ tải đa nguồn, tiền xử lý, 50 test đến train 3 lớp và hiển thị thẳng bảng kết quả lên Job Summary; Job `docker` nhận nguyên artifact `model` từ Job 1 để build image và smoke test trọn 7 endpoint kể cả `POST /reload`.
  >
  > Cuối cùng, em mời bạn **Cường** tổng kết."

---

### PHẦN 5: TỔNG KẾT & HƯỚNG PHÁT TRIỂN — **Khổng Lê Cường** (~1 phút)

#### Slide 11: Tổng kết, Mức độ Trưởng thành MLOps & Hướng phát triển
- **Trên slide:**
  - **Thành quả `v0.2.0` (~Level 1.8 theo Google Cloud MLOps Maturity Model):** Hoàn chỉnh Level 1 (Pipeline tự động, tái lập, Registry, Serving, Monitoring) + ~75% Level 2 (CI 2 Job, 50/50 tests `78,1%` cov, Job Summary, Promotion Gate đa tiêu chí, `POST /reload`). Champion `logreg` đạt **`Macro-F1 = 0.9647`** (`Ham Spec 99,59%`, **`0` smishing lọt sang `ham`**).
  - **Hạn chế trung thực:** Dữ liệu vẫn là tiếng Anh; chưa sinh `dvc.lock`, chưa chạy `conda` trên host, độ phủ unit test của `train.py` còn thấp (`19,7%`, hiện kiểm chứng E2E qua CI), chưa thêm `alerts.yml` cho Grafana và chưa có CD tự động đẩy image lên Cloud.
  - **Hướng mở rộng:** Bổ sung unit test cho `train.run()` (nâng coverage `> 88%`), thêm file `alerts.yml` (Vàng/Đỏ) + script `replay_traffic.py`, bổ sung SMS tiếng Việt qua `data/incoming/` và CD đẩy container lên GHCR / Cloud Run.
- **Lời thoại gợi ý:**
  > "Tổng kết lại, đối chiếu theo thang trưởng thành của Google Cloud MLOps, dự án hiện đạt khoảng **Level 1.8** — hoàn thiện trọn vẹn Level 1 cùng phần lớn hạ tầng tự động hóa của Level 2 ngay trên CPU với 50 bài test đạt độ phủ 78,1%. Nhóm cũng đánh giá trung thực các khoảng trống còn lại để tiến lên Level 2 doanh nghiệp như bổ sung `alerts.yml`, nâng unit test cho `train.py`, mở rộng SMS tiếng Việt qua `data/incoming/` và tự động đẩy container lên Cloud.
  >
  > Em xin cảm ơn thầy và các bạn đã lắng nghe, nhóm em xin sẵn sàng trả lời câu hỏi ạ!"

---

## 3. Bộ Câu Hỏi Phản Biện (Q&A) Giảng Viên Hay Hỏi & Cách Trả Lời

| # | Câu hỏi dự kiến | Người trả lời | Ý trả lời ngắn gọn, trúng trọng tâm |
|---|---|---|---|
| 1 | **Tại sao chọn bộ Mendeley thay vì NUS SMS Corpus? Nhóm xử lý nhược điểm trùng lặp của Mendeley như thế nào?** | Bắc | NUS SMS Corpus 100% là `ham` (0 spam, gây lệch 80:1). Mendeley bổ sung thêm lớp `smishing` và +3.628 tin đe dọa duy nhất, tải zero-auth có SHA-256. Nhóm phát hiện 22% trùng nội bộ & 47% trùng UCI nên viết `clean_dataset()` khử sạch **6.438 dòng trùng** trước khi chia tập → đạt **0% overlap** giữa Train/Val/Test. |
| 2 | **Tại sao lại tinh chỉnh 196 dòng `uci:spam → smishing` thay vì bỏ hết?** | Bắc | Vì UCI là tập 2 lớp cũ nên gán chung mọi tin lừa đảo vào `spam`, trong khi Mendeley phân tách rõ `smishing`. Khi cùng 1 tin xuất hiện là `uci:spam` và `mendeley:smishing`, rule `prefer_more_specific` giữ nhãn chi tiết hơn; còn các xung đột mơ hồ thật sự (232 dòng) thì bị loại sạch. |
| 3 | **Làm sao chống *training–serving skew* khi thêm bước tiền xử lý văn bản?** | Bắc / Anh | Nhóm đóng gói `TextPreprocessor` (`__URL__`, `__PHONE__`, `__MONEY__`, HTML unescape) làm bước 1 bên trong `sklearn.Pipeline` và serialize nguyên khối vào `models/model.joblib`. Khi API chạy `predict_proba`, mọi bước tiền xử lý chạy giống hệt 100% lúc train. |
| 4 | **Tại sao phải chia 3 tập `train/val/test` (70/15/15) thay vì 2 tập?** | Bắc | Để chọn ngưỡng đe dọa tối ưu (`0.60`) độc lập trên tập `val` (`min_ham_specificity >= 0.98`), giữ tập `test` (1.365 mẫu) hoàn toàn kín, tránh làm lạc quan giả chỉ số đánh giá cuối. |
| 5 | **Cơ chế `POST /reload` hoạt động thế nào mà không sợ API đọc file hỏng khi đang train?** | Anh | `registry.py` dùng `tempfile` + `os.replace()` (ghi nguyên tử ở mức hệ điều hành) khi cập nhật `models/model.joblib` và `production.json`. Do đó khi gọi `POST /reload`, API luôn đọc được file hoàn chỉnh, không bao giờ gặp file ghi dở. |
| 6 | **Vì sao Promotion Gate cần 2 điều kiện (`macro_f1` và `ham_specificity`)?** | Bắc / Huy | Nếu chỉ nhìn `macro_f1`, một bản có thể tăng Recall đe dọa nhưng lại chặn nhầm nhiều tin nhắn quan trọng (OTP, ngân hàng). Sàn `min_ham_specificity >= 0.95` chặn tuyệt đối rủi ro đó. |
| 7 | **Khi có dữ liệu SMS mới thì hệ thống tự xử lý thế nào?** | Cường / Bắc | Chỉ cần thả file `.csv`, `.tsv` hoặc `.jsonl` (2 cột `label,text`) vào `data/incoming/` rồi chạy `python -m spam_detection.train`. Pipeline tự động quét, tính lại SHA-256 fingerprint, làm sạch, khử trùng, chia `70/15/15`, chọn ngưỡng trên `val`, thẩm định Promotion Gate và gọi `POST /reload`. |
| 8 | **Tại sao Data Drift không tự động kích hoạt retrain ngay lập tức?** | Huy | Vì Data Drift (vd. tin nhắn dài hơn dịp lễ) chỉ là tín hiệu cảnh báo theo dõi (Warning), chưa chắc làm giảm chất lượng phân loại. Quyết định cập nhật production cần dữ liệu có nhãn mới và bắt buộc đi qua Promotion Gate để chứng minh mô hình mới thực sự tốt hơn. |
| 9 | **Tại sao dùng file-based Registry thay vì MLflow Server và không dùng Airflow?** | Cường | Bài toán SMS chạy thuần CPU (artifact 461 KB, 50 test chạy ~2s, p50 API 3,56 ms). File registry nguyên tử + Hydra + `dvc.yaml` + `POST /reload` đủ đáp ứng MLOps Level 2 mà không tốn RAM/hạ tầng thừa cho PostgreSQL/MLflow/Airflow. |
| 10 | **Nhóm đảm bảo tính tái lập và bảo mật dữ liệu bằng cách nào?** | Cường / Huy | Tái lập: pin version `requirements.txt`, `seed=42`, SHA-256 dữ liệu, Hydra snapshot, `Dockerfile` Python 3.11. Bảo mật: log chỉ 5 đặc trưng số ẩn danh vào `logs/requests.jsonl`, có unit test tự động khẳng định 0% raw SMS lọt ra log. |
| 11 | **Dự án đang ở cấp độ nào theo Google Cloud MLOps Maturity Model và còn thiếu gì để lên Level 2 hoàn chỉnh?** | Cường | Đạt **~Level 1.8**: hoàn thành trọn Level 1 (pipeline tái lập, Registry, Serving, Monitoring) và ~75% Level 2 (CI 2 job, 50 tests `78,1%` cov, Job Summary, Promotion Gate, `POST /reload`). Còn thiếu: CD tự động lên GHCR/Cloud Run, `alerts.yml` Grafana, `dvc.lock` remote và vòng lặp tự động tái huấn luyện theo lịch (CT). |
| 12 | **Trong quá trình triển khai, quy trình MLOps đã giúp nhóm bắt được lỗi thực tế nào đáng nhớ nhất?** | Huy / Bắc | (1) Kiểm toán báo cáo bắt sống lỗi ẩn `sklearn.metrics.log_loss` tự sắp xếp nhãn chuỗi theo bảng chữ cái làm tráo cột `spam`/`smishing` (`1,9191 → 0,0975`), đã khóa bằng test hồi quy `log_loss < 1.0`; (2) Kiểm toán dữ liệu chặn bẫy 100% `ham` của NUS SMS và khử 6.438 dòng trùng lặp đa nguồn; (3) Sửa lỗi `OmegaConf` `${now:...}` khi gọi ngoài Hydra CLI. |

---

## 4. Checklist Chuẩn Bị 5 Phút Trước Khi Lên Thuyết Trình

- [ ] Mở sẵn Docker Desktop và chạy container demo: `docker run --rm -d --name demo-api -p 8000:8000 -v "${PWD}/logs:/app/logs" -v "${PWD}/reports:/app/reports" sms-spam-api`.
- [ ] Mở sẵn 3 tab trình duyệt: GitHub Repo, Tab **Actions** (CI 2 jobs + Job Summary), và Swagger UI (`http://localhost:8000/docs`).
- [ ] Mỗi bạn đọc trước 2–3 câu Q&A đúng phần mình phụ trách ở Mục 3.
- [ ] Sau khi thuyết trình xong, tắt container demo: `docker rm -f demo-api`.
