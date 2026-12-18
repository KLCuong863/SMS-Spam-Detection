# WORKLOG_TODO.md – Danh Sách Công Việc & Quy Tắc Bảo Trì Báo Cáo

File này lưu **các công việc cần làm tiếp theo** và **quy tắc bắt buộc cập nhật báo cáo** cho mọi thành viên và AI Coding Agent làm việc trên dự án `SMS-Spam-Detection`.

---

## 1. QUY TẮC BẮT BUỘC: CẬP NHẬT BÁO CÁO SAU MỌI THAY ĐỔI

> **Bắt buộc áp dụng:** Sau bất kỳ hành động nào dưới đây:
> - Chỉnh sửa hoặc bổ sung **source code** (`src/spam_detection/*`), **cấu hình** (`conf/config.yaml`, `Dockerfile`, `.github/workflows/ci.yaml`), hoặc **dependency** (`requirements.txt`, `environment.yaml`).
> - Cập nhật hoặc thêm mới **bộ test** (`tests/*`).
> - **Chạy lại huấn luyện** (`python -m spam_detection.train` với cấu hình mới, dữ liệu mới, model mới hoặc threshold mới).
>
> **PHẢI cập nhật ngay file báo cáo tổng hợp:** `reports/project_report.md` trước khi kết thúc phiên làm việc hoặc mở Pull Request.

### Checklist cập nhật `reports/project_report.md`

- [ ] **Đầu trang báo cáo:** Cập nhật ngày giờ, nhánh và commit hash đối chiếu mới nhất.
- [ ] **Mục 2 (Hạng mục đã thực hiện):** Thêm hạng mục/commit mới và cập nhật trạng thái PR/merge.
- [ ] **Mục 3–4 (Kiến trúc & Công nghệ):** Cập nhật nếu thay đổi hợp đồng hàm, endpoint API, Dockerfile, CI workflow hoặc phiên bản thư viện.
- [ ] **Mục 5–6 (Dữ liệu & Thông số):** Cập nhật nếu thay đổi tập dữ liệu, tỷ lệ split, tham số TF-IDF, siêu tham số model, hoặc `threshold`/`seed`.
- [ ] **Mục 7 (Kết quả đạt được):**
  - Đồng bộ lại toàn bộ số liệu thật từ `reports/metrics.json` và `reports/evaluation_report.md` (không bao giờ ghi số ước lượng).
  - Cập nhật lại Confusion Matrix (`TN/FP/FN/TP`) và bảng thử nghiệm Hydra override (nếu có chạy thêm).
  - Cập nhật kết quả thực tế của `ruff`, `pre-commit`, `pytest -v`, Docker build và container smoke test.
- [ ] **Mục 8 (Nhận xét & Đánh giá):** Điều chỉnh nhận xét, so sánh model, hạn chế và các lỗi đã khắc phục cho khớp số liệu mới.
- [ ] **Mục 9 (Lịch sử cập nhật báo cáo):** Thêm một dòng vào bảng Change Log mô tả ngắn gọn nội dung vừa cập nhật.

---

## 2. DANH SÁCH CÔNG VIỆC CẦN LÀM (TODO)

### Ưu tiên Cao — Kỹ thuật & Chất lượng code

- [x] **Sửa lỗi `_append_history()` trong `src/spam_detection/train.py` (từ commit `fd97801`):** Đã chuyển sang `set(fieldnames) <= set(existing_fields)`, thêm `lineterminator="\n"` và 2 unit test trong `tests/test_train.py`.
- [x] **Hiển thị `reports/evaluation_report.md` lên GitHub Actions Step Summary:** Đã thêm vào `.github/workflows/ci.yaml` kèm smoke test `/predict/batch`.
- [x] **Nâng cấp API (`latency_ms`, `POST /predict/batch`), thêm `.env.example`, loại `prj tham khao/` khỏi `.gitignore`/`.dockerignore`.**
- [x] **Đồng bộ `README.md`, `works/nguyentacchung.md` và `reports/project_report.md`** (8 metric, sơ đồ Mermaid tô màu, 27 tests).
- [x] **Kiểm chứng lại Docker build + 6/6 API smoke test (`/health`, `/predict`, `/predict/batch`, `422`, log sạch, train trong container).**
- [ ] **Mở Pull Request từ `feat/cuong-env` → `main` trên GitHub:**
  - Kiểm tra cả 2 job CI `test` (có Job Summary) và `docker` xanh, nhờ 1 thành viên approve rồi merge.

### Ưu tiên Trung bình — Nâng cấp MLOps Level 2 (Tùy chọn, chạy trên CPU)

- [ ] **Model Registry + Promotion Gate tối giản (`registry.py` + `promote.py`):** Lưu `models/registry/production.json` bằng ghi nguyên tử (`os.replace`), chỉ promote bản mới khi `f1_spam` tốt hơn bản hiện tại tối thiểu `min_delta`.
- [ ] **Monitoring với Prometheus `/metrics` + `docker-compose.yml`:** Xuất `sms_predictions_total`, `sms_request_latency_seconds`, `sms_input_chars` kèm Prometheus + Grafana.
- [ ] **Data & Label Drift Detection nhẹ (`drift.py` dùng `scipy.stats.ks_2samp` + `chisquare`):** Log chỉ metadata ẩn danh (không log nội dung SMS) để phát hiện trôi phân phối.
- [ ] **Pipeline Versioning bằng `dvc.yaml`:** Tái lập `download → train` bằng `dvc repro`.
- [ ] **Bảng quét ngưỡng (Threshold Sweep: `0.3 / 0.4 / 0.5 / 0.6`):** Tính trực tiếp từ `y_proba` vào `reports/evaluation_report.md`.

### Công việc Thủ công (GitHub & Môn học)

- [ ] **Bật Branch Protection Ruleset cho nhánh `main` trên GitHub** (`Settings → Rules → Rulesets`):
  - Require a pull request before merging (`1` approval).
  - Require status checks to pass: `test`, `docker`.
  - Require conversation resolution before merging.
- [ ] **Điền link repository** (`https://github.com/KLCuong863/SMS-Spam-Detection`) vào file Excel của môn MLOps (IT5414).
- [ ] **Kiểm chứng môi trường `conda`** (`conda env create -f environment.yaml && conda activate sms-spam`) trên một máy có cài conda, sau đó cập nhật mục 7.4 trong `reports/project_report.md`.
- [ ] **Kiểm tra cấu hình `git config user.email`** cục bộ (hiện đang là `neon-210`) nếu muốn các commit mới hiển thị avatar/contribution trên profile GitHub.

---

## 3. CÁC MỐC ĐÃ HOÀN THÀNH (ĐỂ ĐỐI CHIẾU)

- [x] Khởi tạo cấu trúc `src`-layout, dữ liệu UCI (5.574 mẫu), pipeline TF-IDF + LogReg/NB.
- [x] Hoàn thiện và push 4 nhánh feature xếp chồng (`feat/cuong-env`, `feat/bac-data-train`, `feat/anh-api-docker`, `feat/huy-test-ci`).
- [x] Merge PR #1 (`feat/huy-test-ci` tại `73a9f90`) và PR #2 (`feat/cuong-env`) lên `origin/main`.
- [x] Kiểm chứng Docker build, 4 HTTP smoke test API, và tái lập metric giữa Python 3.12 local và Python 3.11 Docker.
- [x] Review & chạy kiểm chứng commit `fd97801` của Huy (`ruff` pass, `pytest -v` 18 passed, `train` pass, sinh `reports/evaluation_report.md`).
- [x] Tạo báo cáo tổng hợp `reports/project_report.md`, file theo dõi `WORKLOG_TODO.md` và kịch bản thuyết trình `reports/presentation_script.md`.
- [x] Hoàn thiện Mức 1 (sửa `_append_history` + `test_train.py`, thêm `latency_ms` & `/predict/batch`, CI Job Summary, `.env.example`, nâng cấp `README.md`/Mermaid & đồng bộ báo cáo; 27/27 pytest, 6/6 pre-commit, Docker build + 6/6 API smoke tests & in-container train pass).
