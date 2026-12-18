# Kịch Bản Thuyết Trình Dự Án: SMS Spam Detection – MLOps (IT5414)

- **Thời lượng dự kiến:** 10 – 12 phút (trình bày + demo trực tiếp 2 phút) + 3 – 5 phút Q&A.
- **Định hướng trọng tâm:** Nhấn mạnh **quy trình MLOps tự động và tái lập được (reproducibility)**, tách cấu hình khỏi code, kiểm thử tự động, đóng gói Docker và CI/CD — đúng tinh thần môn IT5414.

---

## 1. Phân Bổ Thời Gian & Thứ Tự Trình Bày (4 Thành Viên)

| Thứ tự | Thành viên | Thời lượng | Slide phụ trách | Nội dung nói chính |
|---|---|---:|---|---|
| **1** | **Khổng Lê Cường** (20260095E) | ~2 phút | Slide 1 – 3 | Mở đầu, giới thiệu nhóm, mục tiêu bài toán, kiến trúc tổng thể, quản lý môi trường (`conda`/`requirements.txt`), cấu trúc repo `src`-layout & `pre-commit`/`ruff` |
| **2** | **Ngô Việt Bắc** (20260102E) | ~3 phút | Slide 4 – 6 | Dữ liệu UCI (mất cân bằng 13,4%), chia stratified 80/20, chống data leakage bằng `Pipeline`, cấu hình Hydra (`conf/config.yaml`), so sánh 2 model & giải thích kết quả thực nghiệm |
| **3** | **Nguyễn Thế Anh** (20260266E) | ~2,5 phút | Slide 7 – 8 | Thiết kế FastAPI (`lifespan`, `GET /health`, `POST /predict`, validation 422, bảo mật không log text SMS), tối ưu `Dockerfile` (layer cache), **Demo gọi API trực tiếp** |
| **4** | **Hà Ngọc Huy** (20260084E) | ~2,5 phút | Slide 9 – 10 | Bộ test 18 ca (`small_df`, `@pytest.mark.slow`, `tmp_path`), nâng cấp đánh giá (`ROC-AUC`, `PR-AUC`, `Log Loss`, `evaluation_report.md`), CI 2 job (`test` → `docker`) & quy trình Branch/PR |
| **Kết** | **Khổng Lê Cường** (20260095E) | ~1 phút | Slide 11 | Tổng kết ưu điểm, hạn chế hiện tại, hướng phát triển & mời thầy/cô đặt câu hỏi |

---

## 2. Kịch Bản Chi Tiết Từng Slide & Lời Thoại

---

### PHẦN 1: MỞ ĐẦU, KIẾN TRÚC & MÔI TRƯỜNG — **Khổng Lê Cường** (~2 phút)

#### Slide 1: Tiêu đề & Giới thiệu nhóm
- **Trên slide:** Tên đề tài *SMS Spam Detection – End-to-End MLOps Pipeline (IT5414)*, bảng 4 thành viên + MSSV + vai trò, link GitHub (`KLCuong863/SMS-Spam-Detection`).
- **Lời thoại gợi ý:**
  > "Em chào thầy và các bạn. Hôm nay nhóm em gồm 4 thành viên: em là Khổng Lê Cường, cùng các bạn Ngô Việt Bắc, Nguyễn Thế Anh và Hà Ngọc Huy, xin trình bày dự án **Phát hiện tin nhắn SMS Spam** theo quy trình **MLOps**.
  >
  > Trọng tâm của nhóm không phải là xây dựng một mô hình học sâu thật phức tạp, mà là xây dựng một **pipeline tự động, chuẩn hóa và tái lập được 100%** — từ khâu tải dữ liệu, huấn luyện, đánh giá, kiểm thử, đóng gói Docker đến triển khai REST API và kiểm soát chất lượng qua GitHub Actions."

#### Slide 2: Kiến trúc tổng thể & Quy trình MLOps
- **Trên slide:** Sơ đồ Mermaid pipeline từ `reports/project_report.md` (UCI `.zip` → `data.py` → `train.py` + `conf/config.yaml` → `reports/` & `models/model.joblib` → `api.py` → `Dockerfile` → GitHub Actions 2 jobs).
- **Lời thoại gợi ý:**
  > "Trên màn hình là toàn bộ luồng hệ thống của nhóm. Toàn bộ mã nguồn tổ chức theo chuẩn `src`-layout (`src/spam_detection/`), tách rõ 5 module độc lập: `data`, `model`, `evaluate`, `train` và `api`. Các nhóm làm song song trên 4 nhánh feature riêng dựa trên một hợp đồng giao diện thống nhất ngay từ đầu, không push trực tiếp lên `main` mà đi qua Pull Request và CI."

#### Slide 3: Quản lý môi trường & Chuẩn hóa chất lượng code
- **Trên slide:** Hình ảnh/khối tóm tắt `environment.yaml` (Python 3.11), `requirements.txt` (pin version rõ Runtime vs Dev), `.pre-commit-config.yaml` (6 hook), `.gitignore` (loại `data/`, `models/`, `outputs/`, `.env`).
- **Lời thoại gợi ý:**
  > "Để đảm bảo nguyên tắc *'chạy được trên máy em thì cũng chạy được trên máy thầy và trên CI'*, nhóm cố định toàn bộ phiên bản thư viện trong `requirements.txt` và khai báo môi trường Python 3.11 trong `environment.yaml`. Đồng thời, nhóm cài đặt `ruff` và `pre-commit` gồm 6 hook tự động kiểm tra format, lỗi cú pháp, file YAML và chống commit nhầm file lớn trước mỗi lần commit. Dữ liệu thô, model đã train và file cấu hình bí mật đều được loại trừ trong `.gitignore`.
  >
  > Tiếp theo, em xin mời bạn **Bắc** trình bày chi tiết về dữ liệu, cấu hình Hydra và kết quả huấn luyện mô hình."

---

### PHẦN 2: DỮ LIỆU, HYDRA & HUẤN LUYỆN MÔ HÌNH — **Ngô Việt Bắc** (~3 phút)

#### Slide 4: Dữ liệu & Bài toán mất cân bằng lớp
- **Trên slide:**
  - Nguồn: UCI SMS Spam Collection (tải tự động qua `python -m spam_detection.data`).
  - Biểu đồ tròn/cột: **5.574 tin nhắn** = **4.827 ham (86,6%)** và **747 spam (13,4%)**.
  - Split stratified 80/20 (`seed = 42`): **4.459 train** / **1.115 test** (149 spam, 966 ham).
- **Lời thoại gợi ý:**
  > "Về dữ liệu, nhóm sử dụng bộ **UCI SMS Spam Collection** gồm 5.574 tin nhắn tiếng Anh, tải và giải nén tự động từ nguồn UCI mà không commit dữ liệu thô vào Git.
  >
  > Đặc điểm quan trọng của tập dữ liệu là **mất cân bằng lớp**: chỉ có **13,4%** là spam. Vì vậy nếu chỉ nhìn Accuracy, một mô hình luôn đoán 'ham' đã đạt gần 87% nhưng hoàn toàn vô dụng. Do đó nhóm chọn **Precision, Recall, F1 của lớp spam** cùng **PR-AUC** làm thước đo chính, Accuracy chỉ dùng tham khảo.
  >
  > Khi chia tập 80/20, nhóm dùng **stratified split** với `seed = 42` để giữ nguyên tỷ lệ spam (~13,4%) ở cả hai tập. Đặc biệt, bước `TfidfVectorizer` được đóng gói trực tiếp trong `sklearn.pipeline.Pipeline` để đảm bảo từ điển TF-IDF **chỉ fit trên tập train**, tránh hoàn toàn rò rỉ dữ liệu (data leakage)."

#### Slide 5: Quản lý thực nghiệm bằng Hydra & 2 Mô hình
- **Trên slide:**
  - Trích đoạn `conf/config.yaml` (`seed: 42`, `test_size: 0.2`, `threshold: 0.5`, TF-IDF `max_features: 5000, ngram_range: [1, 2], sublinear_tf: true`, `logreg C=10.0`, `naive_bayes alpha=0.1`).
  - Dòng lệnh override: `python -m spam_detection.train models.logreg.C=1.0 features.max_features=3000 train.serve_model=naive_bayes`.
- **Lời thoại gợi ý:**
  > "Toàn bộ siêu tham số không hề hardcode trong code mà đặt gọn trong `conf/config.yaml` quản lý bằng **Hydra**. Nhờ vậy, khi muốn thử nghiệm cấu hình mới — ví dụ đổi hệ số điều chuẩn `C=1.0`, giảm `max_features=3000` và chuyển model phục vụ sang Naive Bayes — nhóm chỉ cần truyền tham số ngay trên dòng lệnh mà không cần sửa bất kỳ dòng code nào. Mỗi lần chạy, Hydra tự lưu lại cấu hình trong `outputs/`, còn metric được ghi ra `reports/metrics.json`, `metrics_history.csv` và hỗ trợ tích hợp tùy chọn Weights & Biases (tự động fallback ra file nếu không có API key)."

#### Slide 6: Kết quả thực nghiệm & So sánh mô hình
- **Trên slide:** Bảng so sánh 2 model + bảng Confusion Matrix (lấy trực tiếp từ `reports/evaluation_report.md`):

| Mô hình | Precision | Recall | **F1 (spam)** | Specificity | ROC-AUC | PR-AUC | Log Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| **TF-IDF + LogReg** | **0.9926** | **0.8993** | **0.9437** | **0.9990** | **0.9922** | **0.9797** | **0.0530** |
| TF-IDF + Multinomial NB | 0.9779 | 0.8926 | 0.9333 | 0.9969 | 0.9886 | 0.9712 | 0.0577 |

  - Confusion Matrix LogReg: **TN = 965**, **FP = 1**, **FN = 15**, **TP = 134**.
- **Lời thoại gợi ý:**
  > "Trên tập test 1.115 mẫu, **Logistic Regression** vượt trội hơn Multinomial Naive Bayes ở mọi chỉ số: F1 lớp spam đạt **0.9437** (so với 0.9333), PR-AUC đạt **0.9797**, và Log Loss thấp hơn (**0.0530** so với 0.0577) cho thấy xác suất dự đoán được hiệu chỉnh tốt hơn.
  >
  > Đáng chú ý nhất là trên 966 tin nhắn bình thường, Logistic Regression chỉ chặn nhầm đúng **1 tin** (`FP = 1`, Specificity 99,9%), điều rất quan trọng trong bài toán thực tế vì chặn nhầm tin OTP hay tin công việc gây hại nhiều hơn là để lọt quảng cáo. Hiện mô hình bỏ sót 15/149 tin spam ở ngưỡng 0.5, nên vẫn còn dư địa tinh chỉnh ngưỡng nếu ưu tiên Recall cao hơn. Nhóm chọn `logreg` lưu thành `models/model.joblib` để phục vụ API.
  >
  > Tiếp theo, em mời bạn **Thế Anh** trình bày phần đóng gói Serving API và Docker."

---

### PHẦN 3: API PHỤC VỤ MÔ HÌNH, DOCKER & DEMO — **Nguyễn Thế Anh** (~2,5 phút)

#### Slide 7: Thiết kế FastAPI (`src/spam_detection/api.py`)
- **Trên slide:**
  - `lifespan`: nạp `models/model.joblib` **1 lần duy nhất** lúc khởi động vào `app.state`; báo lỗi rõ ràng nếu chưa train.
  - `GET /health` → `{"status": "ok", "model_name": "logreg"}`.
  - `POST /predict` → Validate bằng Pydantic (`1–5000` ký tự, chặn chuỗi rỗng / toàn khoảng trắng → **422**), trả về `label`, `spam_probability` (làm tròn 4 chữ số), `model_name`.
  - **Bảo mật:** tuyệt đối không log nội dung tin nhắn người dùng ra console.
- **Lời thoại gợi ý:**
  > "Để đưa mô hình vào sử dụng thực tế, nhóm xây dựng REST API bằng **FastAPI** và **uvicorn**. Thay vì nạp lại model ở mỗi request gây chậm hệ thống, nhóm dùng cơ chế `lifespan` của FastAPI để load `model.joblib` một lần duy nhất khi khởi động và lưu vào `app.state`. Nếu file model chưa tồn tại, server sẽ dừng ngay kèm thông báo hướng dẫn chạy lệnh train.
  >
  > Endpoint `POST /predict` dùng **Pydantic** để kiểm tra dữ liệu đầu vào: nếu tin nhắn rỗng, chỉ có khoảng trắng hoặc thiếu trường `text`, API lập tức trả về mã `422`. Ngoài ra, hệ thống không ghi log nội dung tin nhắn thô ra màn hình để bảo đảm quyền riêng tư dữ liệu người dùng."

#### Slide 8: Đóng gói Docker & Tính tái lập xuyên môi trường (+ DEMO)
- **Trên slide:**
  - Cấu trúc `Dockerfile` (base `python:3.11-slim`, `COPY requirements.txt` + `pip install` trước khi copy code để tận dụng layer cache).
  - `.dockerignore` loại trừ `.git`, `data/`, `tests/`, `.env`, các file nội bộ.
  - Kết quả kiểm chứng: train trong Docker (Python 3.11 Linux) cho **metric khớp tuyệt đối** với chạy local (Python 3.12 Windows).
- **Lời thoại gợi ý (kèm Demo 60–90 giây):**
  > "Trong `Dockerfile`, nhóm sử dụng base image nhẹ `python:3.11-slim` và tách riêng bước cài `requirements.txt` lên trước bước copy source code. Nhờ vậy mỗi lần sửa code, Docker tái sử dụng layer cache nên build lại chỉ mất vài giây. Một điểm nhóm đã kiểm chứng thực tế là khi chạy huấn luyện ngay bên trong container Linux Python 3.11, toàn bộ các chỉ số F1, Precision, Recall đều trùng khớp hoàn toàn với máy Windows Python 3.12 — chứng minh tính tái lập của môi trường.
  >
  > Sau đây em xin demo nhanh API đang chạy trên cổng 8000."
- **Thao tác Demo trực tiếp (chạy sẵn container trước khi lên thuyết trình):**
  ```powershell
  # Chuẩn bị trước giờ thuyết trình:
  docker run --rm -d --name demo-api -p 8000:8000 sms-spam-api

  # Lúc thuyết trình (mở Swagger http://localhost:8000/docs HOẶC chạy 3 lệnh PowerShell):
  Invoke-RestMethod http://localhost:8000/health
  Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body '{"text": "WINNER!! Claim your free prize now"}'
  Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body '{"text": "Are we still meeting for lunch?"}'
  ```
  > *(Chỉ ra kết quả: `/health` trả `ok` + `logreg`; tin quảng cáo trả `spam` với `0.9705`; tin bình thường trả `ham` với `0.0075`.)*
  >
  > "Tiếp theo, em mời bạn **Huy** trình bày phần kiểm thử tự động, báo cáo đánh giá và CI/CD."

---

### PHẦN 4: KIỂM THỬ TỰ ĐỘNG, ĐÁNH GIÁ & CI/CD — **Hà Ngọc Huy** (~2,5 phút)

#### Slide 9: Chiến lược Kiểm thử (`tests/`) & Mở rộng Báo cáo đánh giá
- **Trên slide:**
  - **18 unit & API tests** (`pytest -v` chạy trong ~1,6s):
    - `test_data.py`: kiểm tra phân bố nhãn, tính tái lập split & stratified trên `small_df` (100 dòng tổng hợp, không phụ thuộc mạng) + test đọc đủ 5.574 dòng UCI thật đánh dấu `@pytest.mark.slow`.
    - `test_model.py`: fit/predict/predict_proba cho cả `logreg` & `naive_bayes`, kiểm tra đủ 9 trường metric, edge case `y_proba=None`, xuất `evaluation_report.md`.
    - `test_api.py`: dùng `TestClient` kết hợp `tmp_path` + `monkeypatch` tạo model tạm thời để test cả `/health`, `/predict`, lỗi `422`, và lỗi `RuntimeError` khi thiếu model.
  - Tự động sinh **`reports/evaluation_report.md`** với đầy đủ `Specificity`, `ROC-AUC`, `PR-AUC`, `Log Loss`.
- **Lời thoại gợi ý:**
  > "Để đảm bảo bất kỳ thay đổi nào cũng không làm hỏng hệ thống, nhóm xây dựng bộ **18 bài kiểm thử tự động** bằng `pytest`. Điểm thiết kế đáng chú ý là nhóm tách một fixture dữ liệu tổng hợp `small_df` (100 dòng) và dùng `tmp_path` tạo model tạm cho test API. Nhờ đó 15 test cốt lõi chạy xong chỉ trong hơn 1 giây mà không phụ thuộc file dữ liệu thật hay artifact có sẵn trên máy; riêng test kiểm tra đủ 5.574 dòng dữ liệu UCI được gắn nhãn `@pytest.mark.slow`.
  >
  > Ở bản cập nhật mới nhất, nhóm cũng mở rộng module đánh giá để tính thêm `Specificity`, `ROC-AUC`, `PR-AUC`, `Log Loss` và tự động xuất file báo cáo Markdown `reports/evaluation_report.md` sau mỗi lần huấn luyện."

#### Slide 10: Pipeline CI/CD 2 Job trên GitHub Actions & Quản lý nhánh
- **Trên slide:** Sơ đồ 2 job trong `.github/workflows/ci.yaml`:
  - **Job 1 (`test`):** Setup Python 3.11 (cache pip) → `ruff check` & `ruff format --check` → tải data → `pytest -v` → `train` → upload 2 artifact (`reports` và `model`).
  - **Job 2 (`docker`, `needs: test`):** Download artifact `model` (không train lại) → `docker build` → chạy container & smoke test `curl /health` + `POST /predict`.
  - Quyền tối thiểu `permissions: contents: read`; quy trình PR + Branch Protection yêu cầu cả 2 job xanh và 1 approval.
- **Lời thoại gợi ý:**
  > "Tất cả các bước trên được tự động hóa trên **GitHub Actions** mỗi khi có push hoặc Pull Request vào nhánh `main`. Workflow được chia làm 2 job tách biệt:
  > - Job **`test`** kiểm tra lint/format bằng `ruff`, chạy toàn bộ `pytest`, huấn luyện mô hình và upload artifact `reports` cùng `model`.
  > - Job **`docker`** chỉ chạy khi `test` thành công, tải lại đúng artifact `model` vừa train (không train lại gây lãng phí), build Docker image và thực hiện smoke test gọi thật vào `/health` và `/predict` của container.
  >
  > Sau đây em mời bạn **Cường** tổng kết phần trình bày của nhóm."

---

### PHẦN 5: TỔNG KẾT & HƯỚNG PHÁT TRIỂN — **Khổng Lê Cường** (~1 phút)

#### Slide 11: Tổng kết, Hạn chế & Hướng phát triển
- **Trên slide:**
  - **Đã đạt được:** Pipeline end-to-end tái lập được (Python 3.11 Docker ≡ Python 3.12 local), LogReg F1 = `0.9437` / FP chỉ `1/966`, 18 tests pass, Docker & CI 2 job tự động.
  - **Hạn chế:** Tập dữ liệu UCI chỉ có tiếng Anh và thu thập lâu; Recall spam ở ngưỡng `0.5` là `89,9%` (sót 15/149 tin); chưa có giám sát data drift khi vận hành lâu dài.
  - **Hướng phát triển:** Tinh chỉnh ngưỡng quyết định (threshold tuning trên validation), bổ sung dữ liệu tiếng Việt/đa ngữ, tích hợp MLflow/W&B model registry và giám sát drift định kỳ.
- **Lời thoại gợi ý:**
  > "Tổng kết lại, nhóm đã hoàn thiện đầy đủ một vòng đời MLOps cơ bản cho bài toán phát hiện SMS spam: tách cấu hình với Hydra, tái lập được kết quả xuyên môi trường, có 18 bài test tự động, đóng gói Docker gọn nhẹ và CI kiểm chứng cả code lẫn container.
  >
  > Nhóm cũng nhìn nhận rõ một số hạn chế như dữ liệu nguồn đơn ngữ tiếng Anh đã cũ và Recall còn bỏ sót 15 tin spam ở ngưỡng 0.5 — đây là các điểm nhóm có thể cải thiện tiếp bằng threshold tuning, mở rộng dữ liệu và thêm theo dõi data drift.
  >
  > Phần trình bày của nhóm em đến đây là kết thúc. Em xin cảm ơn thầy và các bạn đã lắng nghe, nhóm em rất mong nhận được câu hỏi và góp ý ạ!"

---

## 3. Bộ Câu Hỏi Phản Biện (Q&A) Giảng Viên Hay Hỏi & Cách Trả Lời

| # | Câu hỏi dự kiến từ giảng viên | Người nên trả lời | Ý trả lời ngắn gọn, trúng trọng tâm |
|---|---|---|---|
| 1 | **Tại sao không dùng Accuracy làm metric chính? Tại sao chọn Logistic Regression thay vì Naive Bayes?** | Bắc | Vì spam chỉ chiếm 13,4%; luôn đoán `ham` đã đạt Accuracy 86,6% nhưng Recall = 0. Chọn `logreg` vì cao hơn NB ở tất cả chỉ số (F1 `0.9437` vs `0.9333`, PR-AUC `0.9797` vs `0.9712`, Log Loss `0.0530` vs `0.0577`) và chỉ chặn nhầm 1/966 tin thật (`FP = 1`). |
| 2 | **Làm sao chứng minh không bị Data Leakage ở bước TF-IDF?** | Bắc | Trong `model.py`, `TfidfVectorizer` nằm bên trong `sklearn.pipeline.Pipeline`. Khi gọi `pipeline.fit(train_df["text"], train_df["label"])`, TF-IDF chỉ học từ điển và trọng số IDF từ 4.459 mẫu train; trên tập test chỉ gọi `transform` gián tiếp qua `predict_proba`. |
| 3 | **Tại sao phải dùng Hydra thay vì sửa biến trực tiếp trong file Python?** | Bắc | Để tách cấu hình khỏi mã nguồn: thay đổi siêu tham số (`C`, `max_features`, `threshold`, `serve_model`) trực tiếp qua CLI mà không tạo diff code; mỗi lần chạy Hydra tự lưu snapshot config vào `outputs/` giúp truy vết và tái lập thí nghiệm. |
| 4 | **Trong Dockerfile, tại sao phải `COPY requirements.txt` rồi `pip install` trước khi `COPY src/`?** | Anh | Để tận dụng Docker layer cache. `requirements.txt` ít thay đổi còn `src/` thay đổi liên tục; đặt `pip install` lên trước giúp Docker không phải tải và cài lại toàn bộ thư viện mỗi lần sửa code. |
| 5 | **Tại sao dùng `lifespan` của FastAPI thay vì load model trong hàm `/predict`?** | Anh | Load `joblib` trong `/predict` sẽ phải đọc ổ đĩa ở mọi request, gây trễ lớn. `lifespan` nạp model một lần duy nhất vào `app.state` lúc khởi động và fail-fast bằng `RuntimeError` nếu thiếu file `model.joblib`. |
| 6 | **Tại sao CI tách thành 2 job `test` và `docker`, và truyền `model` qua artifact?** | Huy | Tách 2 job giúp cô lập trách nhiệm (báo rõ lỗi ở test hay ở đóng gói Docker) và có thể đặt cả 2 tên check (`test`, `docker`) vào Branch Protection. Truyền `model` qua artifact giúp job `docker` dùng đúng model vừa kiểm thử mà không tốn thời gian train lại. |
| 7 | **Tại sao test API không đọc trực tiếp `models/model.joblib` trên máy?** | Huy | Vì `models/` bị `.gitignore` nên trên máy mới clone hoặc CI chạy test trước train sẽ chưa có file này. `test_api.py` dùng `tmp_path` + `monkeypatch` tạo model tạm từ `small_df` giúp bộ test tự chủ, nhanh (~1,5s) và không phụ thuộc trạng thái cục bộ. |
| 8 | **Nếu muốn giảm số tin spam bị bỏ sót (FN = 15), nhóm sẽ làm gì?** | Bắc / Cường | Không nhất thiết phải đổi mô hình nặng hơn ngay: vì PR-AUC của LogReg đã rất cao (`0.9797`), bước đầu là quét ngưỡng `threshold` (ví dụ hạ từ `0.5` xuống `0.35–0.40` qua validation/CV) để tăng Recall đồng thời kiểm soát FP không tăng quá mức chấp nhận. |
| 9 | **Tại sao không commit thư mục `data/` và `models/` lên Git?** | Cường | Git không phù hợp lưu file dữ liệu và binary model lớn (làm phình lịch sử repo); dữ liệu lấy tự động từ nguồn UCI (`data.py`) và model được sinh tái lập bằng `train.py` hoặc lưu ở artifact/registry riêng. |
| 10 | **Nhóm đảm bảo tính tái lập (reproducibility) bằng những cơ chế nào?** | Cường | 4 lớp: (1) Pin toàn bộ phiên bản thư viện trong `requirements.txt`, (2) Cố định `seed = 42` trong `conf/config.yaml` cho split và model, (3) Đóng gói môi trường bằng `environment.yaml` và `Dockerfile` (`python:3.11-slim`), (4) Kiểm chứng thực tế train trong Docker Linux Python 3.11 ra metric trùng khớp local Windows Python 3.12. |

---

## 4. Checklist Chuẩn Bị 5 Phút Trước Khi Lên Thuyết Trình

- [ ] Mở sẵn Docker Desktop và chạy container demo: `docker run --rm -d --name demo-api -p 8000:8000 sms-spam-api`.
- [ ] Mở sẵn 3 tab trình duyệt:
  1. Trang repo GitHub (`https://github.com/KLCuong863/SMS-Spam-Detection`)
  2. Tab **Actions** của repo (cho thấy workflow CI xanh)
  3. Swagger UI (`http://localhost:8000/docs`) để bấm *Try it out* cho `GET /health` và `POST /predict` ngay trên trình duyệt nếu không muốn gõ terminal.
- [ ] Mỗi bạn đọc trước 2–3 câu Q&A đúng phần mình phụ trách ở Mục 3.
- [ ] Sau khi thuyết trình xong, tắt container demo: `docker rm -f demo-api`.
