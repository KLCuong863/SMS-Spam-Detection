# Kịch Bản Thuyết Trình Dự Án: SMS Spam Detection – MLOps (IT5414)

- **Thời lượng dự kiến:** 10 – 12 phút (trình bày + demo trực tiếp 2 phút) + 3 – 5 phút Q&A.
- **Định hướng trọng tâm:** Nhấn mạnh **quy trình MLOps tự động và tái lập được (reproducibility)**, tách cấu hình khỏi code, kiểm thử tự động, đóng gói Docker và CI/CD — đúng tinh thần môn IT5414.

---

## 1. Phân Bổ Thời Gian & Thứ Tự Trình Bày (4 Thành Viên)

| Thứ tự | Thành viên | Thời lượng | Slide phụ trách | Nội dung nói chính |
|---|---|---:|---|---|
| **1** | **Khổng Lê Cường** (20260095E) | ~2 phút | Slide 1 – 3 | Mở đầu, giới thiệu nhóm, mục tiêu bài toán, kiến trúc tổng thể, quản lý môi trường (`conda`/`requirements.txt`), cấu trúc repo `src`-layout & `pre-commit`/`ruff` |
| **2** | **Ngô Việt Bắc** (20260102E) | ~3 phút | Slide 4 – 6 | Dữ liệu UCI (mất cân bằng 13,4%), chia stratified 80/20, chống data leakage, Hydra + `dvc.yaml`, so sánh 2 model, **Threshold Sensitivity (`0.30–0.60`)** & **Model Registry / Promotion Gate** |
| **3** | **Nguyễn Thế Anh** (20260266E) | ~2,5 phút | Slide 7 – 8 | FastAPI (`lifespan`, `/health`, `/model`, `/predict`, `/predict/batch`, `/metrics`, `/drift`, `latency_ms`), bảo mật chỉ log metadata ẩn danh, `Dockerfile` + `docker-compose.yml` (Prometheus + Grafana), **Demo gọi API trực tiếp** |
| **4** | **Hà Ngọc Huy** (20260084E) | ~2,5 phút | Slide 9 – 10 | Bộ **40 bài test** (`small_df`, `@pytest.mark.slow`, `tmp_path`, test registry/drift/privacy), **KS + Chi-square Drift Detection**, báo cáo `evaluation_report.md` tự động lên **CI Job Summary**, CI 2 job (`test` → `docker`) |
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
  - **Quét ngưỡng (`threshold_sweep`):** `0.30` đạt F1 **0.9521** (FN giảm 15 → 10, FP = 4); `0.50` cân bằng (FP = 1); `0.60` đạt Precision **1.0000** (FP = 0).
  - **Promotion Gate (`promote.py` + `registry.py`):** đã kiểm chứng thực tế khi thử override `C=1.0, max_features=3000` (F1 tụt còn `0.9004`), cổng tự động **REJECT (`delta -0.0433`)** và giữ nguyên bản production `0.9437` trong `models/registry/production.json` (ghi nguyên tử `os.replace`).
- **Lời thoại gợi ý:**
  > "Trên tập test 1.115 mẫu, **Logistic Regression** vượt trội hơn Multinomial Naive Bayes ở mọi chỉ số: F1 lớp spam đạt **0.9437** (so với 0.9333), PR-AUC đạt **0.9797**, và Log Loss thấp hơn (**0.0530** so với 0.0577).
  >
  > Đáng chú ý là trên 966 tin bình thường, Logistic Regression chỉ chặn nhầm đúng **1 tin** (`FP = 1`). Ngoài ra, bảng quét ngưỡng cho thấy nếu ưu tiên bắt tối đa spam thì hạ ngưỡng xuống `0.30` giúp F1 đạt **0.9521** (giảm sót spam từ 15 xuống 10), còn nâng lên `0.60` đạt Precision tuyệt đối **1.0000**. Đặc biệt, nhóm đã tích hợp **Model Registry & Promotion Gate**: mọi model mới chỉ được đẩy lên production nếu `f1_spam` tốt hơn bản đang chạy — khi nhóm thử cấu hình yếu hơn (`F1 = 0.9004`), hệ thống tự động từ chối và giữ nguyên bản `0.9437`.
  >
  > Tiếp theo, em mời bạn **Thế Anh** trình bày phần đóng gói Serving API, Docker Compose và giám sát Prometheus/Grafana."

---

### PHẦN 3: API PHỤC VỤ MÔ HÌNH, DOCKER & DEMO — **Nguyễn Thế Anh** (~2,5 phút)

#### Slide 7: Thiết kế FastAPI (`src/spam_detection/api.py`) & Prometheus Monitoring
- **Trên slide:**
  - `lifespan`: nạp `models/model.joblib` **1 lần duy nhất** lúc khởi động vào `app.state`; báo `RuntimeError` nếu chưa train.
  - Đầy đủ 6 endpoint: `GET /health`, `GET /model` (thông tin registry), `GET /metrics` (5 chỉ số Prometheus), `GET /drift`, `POST /predict` & `POST /predict/batch` (1–256 tin, validation `422`, trả kèm `latency_ms` ~1 ms).
  - **Bảo mật dữ liệu:** chỉ ghi log **5 đặc trưng số ẩn danh** (`n_chars`, `n_words`, `digit_ratio`, `upper_ratio`, `has_url`) vào `logs/requests.jsonl`, tuyệt đối không lưu hay in nội dung tin nhắn SMS.
- **Lời thoại gợi ý:**
  > "Để phục vụ mô hình ở mức production, nhóm xây dựng REST API bằng **FastAPI** kết hợp **Prometheus**. Cơ chế `lifespan` nạp model một lần duy nhất khi khởi động. Ngoài `POST /predict` trả kèm `latency_ms` (~1 ms), API hỗ trợ `POST /predict/batch` xử lý tối đa 256 tin cùng lúc, `GET /model` tra cứu phiên bản trong registry, `GET /metrics` xuất chỉ số cho Prometheus/Grafana và `GET /drift` kiểm tra trạng thái trôi dữ liệu. Đặc biệt, hệ thống tuyệt đối không ghi nội dung tin nhắn thô ra log — chỉ lưu 5 đặc trưng số ẩn danh phục vụ theo dõi drift."

#### Slide 8: Đóng gói Docker, Docker Compose & Demo Trực Tiếp
- **Trên slide:**
  - `Dockerfile` (`python:3.11-slim`, layer cache cho `requirements.txt`) + `docker-compose.yml` chạy trọn bộ **API (`:8000`) + Prometheus (`:9090`) + Grafana (`:3000`)** kèm dashboard dựng sẵn.
  - Kết quả kiểm chứng: train trong container Linux Python 3.11 khớp tuyệt đối nhãn dự đoán, Confusion Matrix (`[[965, 1], [15, 134]]`) và F1 (`0.9437`) với máy Windows Python 3.12.
- **Lời thoại gợi ý (kèm Demo 60–90 giây):**
  > "Nhóm đóng gói API bằng `python:3.11-slim` tận dụng Docker layer cache và bổ sung `docker-compose.yml` để khởi chạy cả API, Prometheus và Grafana chỉ bằng một lệnh `docker compose up -d`. Sau đây em xin demo nhanh API đang chạy trên cổng 8000."
- **Thao tác Demo trực tiếp (chạy sẵn container trước khi lên thuyết trình):**
  ```powershell
  # Chuẩn bị trước giờ thuyết trình:
  docker run --rm -d --name demo-api -p 8000:8000 -v "${PWD}/logs:/app/logs" -v "${PWD}/reports:/app/reports" sms-spam-api

  # Lúc thuyết trình (mở Swagger http://localhost:8000/docs HOẶC chạy lệnh PowerShell):
  Invoke-RestMethod http://localhost:8000/model
  Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body '{"text": "WINNER!! Claim your free prize now"}'
  Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict/batch -ContentType 'application/json' -Body '{"texts": ["WINNER!! Claim your free prize now", "Are we still meeting for lunch?"]}'
  (Invoke-WebRequest http://localhost:8000/metrics).Content -split "`n" | Select-String "^sms_" | Select-Object -First 8
  ```
  > *(Chỉ ra kết quả: `/model` trả đúng `production.json`; `/predict` và `/predict/batch` chạy ~1 ms; `/metrics` tăng bộ đếm Prometheus trực tiếp.)*
  >
  > "Tiếp theo, em mời bạn **Huy** trình bày phần kiểm thử tự động 40 test, phát hiện drift và CI/CD."

---

### PHẦN 4: KIỂM THỬ TỰ ĐỘNG, ĐÁNH GIÁ & CI/CD — **Hà Ngọc Huy** (~2,5 phút)

#### Slide 9: Chiến lược Kiểm thử (40 tests) & Phát hiện Trôi Dữ liệu (`drift.py`)
- **Trên slide:**
  - **40 unit & API tests** (`pytest -v` chạy trong ~1,8s): bao phủ dữ liệu (`small_df` + `@pytest.mark.slow`), mô hình & `threshold_sweep`, lịch sử CSV chuẩn LF (`test_train.py`), Registry & Promotion Gate (`test_registry_promote.py`), Drift Detection (`test_drift.py`), và API (`/health`, `/model`, `/metrics`, `/drift`, `/predict`, `/predict/batch`, test chống lộ raw SMS).
  - **Drift Detection ẩn danh (`drift.py`):** kiểm định KS 2 mẫu (`scipy.stats.ks_2samp`) cho 5 đặc trưng số + Chi-square (`chisquare`) cho label shift, xuất `reports/drift_latest.json` và cập nhật gauge `sms_drift_detected`.
- **Lời thoại gợi ý:**
  > "Để đảm bảo mọi thành phần MLOps hoạt động tin cậy, nhóm mở rộng bộ kiểm thử lên **40 bài test tự động** bằng `pytest`, chạy xong chỉ trong chưa đầy 2 giây nhờ fixture tổng hợp `small_df` và thư mục cô lập `tmp_path` — bao gồm cả test chặn hồi quy ở Promotion Gate, test phát hiện drift và test khẳng định log không bao giờ chứa tin nhắn gốc.
  >
  > Về giám sát chất lượng dữ liệu sau triển khai, module `drift.py` so sánh metadata ẩn danh của các request gần đây với tập huấn luyện gốc bằng kiểm định KS và Chi-square để cảnh báo sớm khi phân phối văn bản hoặc tỷ lệ spam biến động bất thường."

#### Slide 10: Pipeline CI/CD 2 Job + Job Summary & DVC
- **Trên slide:** Sơ đồ 2 job trong `.github/workflows/ci.yaml`:
  - **Job 1 (`test`):** Setup Python 3.11 (cache pip) → `ruff check` & `ruff format --check` → tải data → `pytest -v` (40 tests) → `docker compose config -q` → `train` → **đẩy `reports/evaluation_report.md` trực tiếp lên GitHub Actions Job Summary** → upload artifact `reports` & `model`.
  - **Job 2 (`docker`, `needs: test`):** Download artifact `model` → `docker build` → smoke test đủ 6 endpoint (`/health`, `/model`, `/metrics`, `/drift`, `/predict`, `/predict/batch`).
  - `dvc.yaml` khai báo 2 stage `download → train` sẵn sàng cho `dvc repro`.
- **Lời thoại gợi ý:**
  > "Toàn bộ quy trình được tự động hóa trên **GitHub Actions** với 2 job tách biệt: job `test` kiểm tra lint, chạy 40 bài test, xác thực file `docker-compose.yml`, huấn luyện mô hình và **hiển thị trực tiếp bảng kết quả `evaluation_report.md` ngay trên trang Job Summary của GitHub Actions**; job `docker` kế thừa artifact `model`, build image và smoke test toàn bộ 6 endpoint của container.
  >
  > Sau đây em mời bạn **Cường** tổng kết phần trình bày của nhóm."

---

### PHẦN 5: TỔNG KẾT & HƯỚNG PHÁT TRIỂN — **Khổng Lê Cường** (~1 phút)

#### Slide 11: Tổng kết, Hạn chế & Hướng phát triển
- **Trên slide:**
  - **Đã đạt được (MLOps Level 2 trên CPU):** Pipeline tái lập (`Hydra` + `dvc.yaml`), LogReg F1 = `0.9437` (đạt `0.9521` ở ngưỡng `0.30`), Promotion Gate chặn hồi quy, **40 tests pass**, Docker Compose (API + Prometheus + Grafana), Drift Detection ẩn danh (KS + Chi-square) & CI 2 job kèm Job Summary.
  - **Hạn chế:** Tập dữ liệu UCI chỉ có tiếng Anh và thu thập lâu; chưa có vòng tự động thu thập nhãn người dùng (human-in-the-loop feedback) để retrain khép kín.
  - **Hướng phát triển:** Bổ sung dữ liệu SMS tiếng Việt/đa ngữ, thêm endpoint `/feedback` gom nhãn sửa sai và tự động kích hoạt retrain khi `drift_detected = true`.
- **Lời thoại gợi ý:**
  > "Tổng kết lại, nhóm đã hoàn thiện trọn vòng đời **MLOps Level 2** gọn nhẹ trên CPU cho bài toán phát hiện SMS spam: tách cấu hình bằng Hydra & `dvc.yaml`, bảo vệ chất lượng bằng Model Registry & Promotion Gate, kiểm chứng với 40 bài test tự động, đóng gói Docker Compose tích hợp Prometheus/Grafana và giám sát trôi dữ liệu ẩn danh mà không làm lộ nội dung tin nhắn.
  >
  > Nhóm cũng nhìn nhận rõ hạn chế như tập dữ liệu nguồn chỉ có tiếng Anh và chưa có vòng feedback tự động retrain — đây là hướng mở rộng tiếp theo nếu đưa hệ thống vào thực tế.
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
