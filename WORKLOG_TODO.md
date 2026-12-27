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
- [x] **Xây dựng hệ thống `sms_v2` Online MLOps thuần nhất:** `AutoDriftMonitor` (`drift_monitor.py`), `drift.py` nâng cấp (atomic write, `min_samples=30`, `drift_history.jsonl`, `trim_request_log`, `--watch`), `retrain_watcher.py`, `monitoring_v2/` (11 panels + `alerts.yml`), cô lập hoàn toàn khỏi `v1` (`sms-spam-v2`, `:8001/:19091/:3001`), tách bỏ phần Offline/LAN khỏi `sms_v2` (giữ nguyên trên nhánh riêng `feat/huy-offline-model-transfer`).
- [x] **Đồng bộ toàn bộ tài liệu `README.md`, `docs/SYSTEM_ARCHITECTURE_V2.md`, `docs/CHANGELOG_V1_TO_V2.md`, `reports/project_report.md` và `reports/presentation_script_v2.md`** (11 module, 61 tests trong 10 file, 9 API endpoints).
- [x] **Kiểm chứng toàn bộ QA cục bộ (`ruff`, `6/6 pre-commit`, `61/61 pytest`, `docker compose config -q`) & 6 container sống `v1` + `v2` song song.**
- [ ] **Mở Pull Request từ `sms_v2` → `main` trên GitHub:**
  - Kiểm tra cả 2 job CI `test` (có Job Summary) và `docker` (9 API smoke tests) xanh, nhờ 1 thành viên approve rồi merge.

### Ưu tiên Trung bình — Nâng cấp MLOps Level 2 (ĐÃ HOÀN THÀNH CỤC BỘ)

- [x] **Model Registry + Promotion Gate (`registry.py` + `promote.py`):** Lưu `models/registry/production.json` bằng ghi nguyên tử (`os.replace`) & `history.jsonl`, chặn thành công candidate hồi quy (`delta -0.0433`).
- [x] **Monitoring với Prometheus `/metrics` + `/model` + `/drift` + `docker-compose.yml` + `monitoring/`:** Xuất đủ 5 metric Prometheus, cấu hình sẵn Prometheus + Grafana dashboard, `docker compose config -q` pass.
- [x] **Data & Label Drift Detection ẩn danh (`drift.py` dùng `scipy.stats.ks_2samp` + `chisquare`):** Log chỉ metadata số (test khẳng định không chứa raw SMS), chạy kiểm chứng thành công trên log container.
- [x] **Pipeline Versioning bằng `dvc.yaml` + `.dvcignore`:** 2 stage `download → train`.
- [x] **Bảng quét ngưỡng (`threshold_sweep`: `0.30 / 0.40 / 0.50 / 0.60`):** Xuất tự động vào `reports/evaluation_report.md` (ngưỡng `0.30` đạt F1 **0.9521**).
- [x] **Commit & push bản Mức 2 lên `feat/cuong-env`** và đồng bộ `README.md`, `reports/project_report.md`, `reports/presentation_script.md`.
- [ ] **Mở Pull Request từ `feat/cuong-env` → `main` trên GitHub** để CI chạy kiểm chứng tự động (Job Summary + Compose + Docker smoke tests), nhờ 1 thành viên approve rồi merge.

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
- [x] Hoàn thiện Mức 2 – MLOps Level 2 trên CPU (`registry.py`, `promote.py`, `drift.py`, `threshold_sweep`, Prometheus `/metrics` + `/model` + `/drift`, `monitoring/` + `docker-compose.yml`, `dvc.yaml`; 40/40 pytest, 6/6 pre-commit, `docker compose config`, Docker build & live drift smoke test pass).
- [x] Tích hợp tự động tính **Learning Curve (`25%/50%/75%/100%`)** vào `evaluate.py` + `train.py` + `conf/config.yaml` (`41/41 pytest`), đánh giá chất lượng dataset, và hoàn thiện báo cáo cuối kỳ tập trung Pipeline MLOps (`reports/draft_v2/final_report.md` kèm 9 hình thực nghiệm/kiến trúc `01..09_*.png`, Data Card, Decision Log, Sequence/Flowchart).
- [x] **Nâng cấp 3 lớp (`ham/spam/smishing`), đa nguồn & tiền xử lý 2 tầng:** tích hợp UCI + Mendeley `Dataset_10191.csv` (SHA-256) + auto-ingest `data/incoming/`, thêm `preprocess.py` (`clean_dataset` khử trùng + `TextPreprocessor` trong `sklearn.Pipeline`), chia 3 tập `train/val/test` (70/15/15, chọn ngưỡng trên `val` = `0.60`), Promotion Gate (`macro_f1` + `min_ham_specificity`), thêm `POST /reload`, `dvc.yaml` 3 stage (`download → preprocess → train`); đạt **`Macro-F1 = 0.9647`**, **`Ham Specificity = 0.9959`**, **`Log Loss = 0.0975`**, **50/50 pytest PASS**.
- [x] **Nhánh `sms_v2` — Auto-Updating Drift, Cô lập Container (`8001`/`19091`/`3001`) & 61 Tests A→Z:** nâng cấp `drift.py` (atomic write, `min_samples`, `drift_history.jsonl`, log trimming, `--watch`), thêm `drift_monitor.py` (`AutoDriftMonitor` dual-trigger), tích hợp `api.py` (`POST /drift/check`, `GET /drift/history`, 14+ Prometheus metrics), tách riêng `monitoring_v2/` (Grafana 11 panel + `alerts.yml`, giữ nguyên `monitoring/` v1), `train.py` auto-reload hook + `retrain_watcher.py`, cô lập Compose `name: sms-spam-v2` / `sms-spam-v2-{api,prometheus,grafana}` / `image: sms-spam-api:v2`, giữ bộ `demo/` 30 mẫu (PR #11), bổ sung `tests/test_e2e_v2.py` (**61/61 pytest PASS**), đồng bộ `docs/SYSTEM_ARCHITECTURE_V2.md`, `docs/CHANGELOG_V1_TO_V2.md`, `reports/presentation_script_v2.md`.
