# Bộ Báo Cáo Cuối Kỳ — SMS Spam & Smishing Detection (MLOps IT5414)

- **Trường:** Đại học Bách khoa Hà Nội — Học phần **MLOps — Vận hành hệ thống học máy (`IT5414`)**
- **Repository:** https://github.com/KLCuong863/SMS-Spam-Detection
- **Phiên bản hệ thống đối chiếu:** `v0.2.0` (nhánh `feat/cuong-env`, ngày cập nhật `2026-12-19`)
- **Bài toán:** Phân loại tự động tin nhắn SMS thành **3 lớp** (`ham`, `spam`, `smishing`) theo vòng đời **MLOps thuần CPU (Google Cloud Maturity ~Level 1.8)** — tái lập được, kiểm chứng được, bảo vệ quyền riêng tư.

---

## 1. Cấu trúc Bộ Báo Cáo (`final_reports/`)

| Tài liệu | Vai trò | Nội dung trọng tâm |
| :--- | :--- | :--- |
| **[FINAL_REPORT.md](FINAL_REPORT.md)** | **Báo cáo cuối kỳ tổng hợp chuẩn HUST (13 mục + Phụ lục)** | Bản báo cáo hoàn chỉnh duy nhất để nộp môn học: Bìa chuẩn học thuật, Tóm tắt Điều hành, Phân công nhóm, Đề xuất A–D & 8 Trụ cột MLOps, Data Card, Mô hình 3 lớp, Pipeline 6 bước, Độ phủ mã `78,1%`, Công thức & bảng KS/Chi-square 5 đặc trưng, **5 Sự cố Vận hành Thật**, Đánh giá **Google Cloud MLOps Maturity (~Level 1.8)**, Runbook, Tài liệu tham khảo & 9 hình minh họa. |
| **[01_DATA_AND_PREPROCESSING.md](01_DATA_AND_PREPROCESSING.md)** | **Chuyên đề 1 — Dữ liệu & Tiền xử lý 2 tầng** | Nguồn UCI + Mendeley (SHA-256) + `data/incoming/`, Data Card chuẩn, kiểm toán trùng lặp/xung đột, kiến trúc `preprocess.py` (offline + `TextPreprocessor`), chia 3 tập `70/15/15` (`0% overlap`) và rủi ro dữ liệu. |
| **[02_MODEL_AND_EVALUATION.md](02_MODEL_AND_EVALUATION.md)** | **Chuyên đề 2 — Mô hình 3 lớp & Đánh giá** | So sánh `logreg` vs `naive_bayes`, ma trận nhầm lẫn 3×3, ROC One-vs-Rest, tự động chọn ngưỡng trên `val` (`0.60`), Đường cong học 3 lớp (`Learning Curve`), Hydra config và Promotion Gate đa tiêu chí. |
| **[03_PIPELINE_AND_ARCHITECTURE.md](03_PIPELINE_AND_ARCHITECTURE.md)** | **Chuyên đề 3 — Kiến trúc & Pipeline MLOps 6 bước** | Sơ đồ vòng đời 6 bước, kiến trúc 10 thành phần, bảng Stage Contract, hợp đồng giao diện 9 module, bảng Quyết định kỹ thuật (Decision Log), ma trận 10 Failure Modes, Sequence Diagram & Cây quyết định Drift → Retrain. |
| **[04_SERVING_MONITORING_CICD.md](04_SERVING_MONITORING_CICD.md)** | **Chuyên đề 4 — Serving, Giám sát, Kiểm thử & CI/CD** | FastAPI 7 endpoint (kể cả `POST /reload` nạp nóng), Benchmark độ trễ Online vs Batch, bảo mật log ẩn danh (`0% raw SMS`), Docker Compose + Prometheus/Grafana, công thức & bảng chi tiết KS-Test 5 đặc trưng + Chi-square 3 lớp, 50 test (`78,1%` coverage) & CI/CD 2 job. |
| **[figures/](figures/)** | **9 biểu đồ & sơ đồ độ phân giải cao** | Toàn bộ 9 ảnh PNG thực nghiệm và sơ đồ kiến trúc `01..09_*.png` trích xuất trực tiếp từ dữ liệu và benchmark thật của bản `v0.2.0`. |

---

## 2. Tóm tắt Kết quả Kiểm chứng Cốt lõi (`v0.2.0`)

| Hạng mục | Kết quả thực tế đã kiểm chứng |
| :--- | :--- |
| **Dữ liệu & Tiền xử lý** | `15.765` dòng thô (UCI + Mendeley, xác thực SHA-256) → khử `6.438` trùng + tinh chỉnh `196` `uci:spam → smishing` + loại `232` xung đột → **`9.095` tin duy nhất** (`4.888 ham`, `1.876 spam`, `2.331 smishing`) |
| **Chia tập & Chống rò rỉ** | Stratified **70 / 15 / 15** (`seed = 42`): Train `6.366` / Val `1.364` / Test `1.365` — **overlap = 0 / 0 / 0** |
| **Mô hình Champion (`logreg`)** | **`Macro-F1 = 0,9647`**, **`Ham Specificity = 0,9959`** (chỉ 3 FP/734 ham), **`PR-AUC = 0,9846`**, **`ROC-AUC OvR = 0,9939`**, **`Log Loss = 0,0975`**, **`0` tin `smishing` lọt sang `ham`** |
| **Chọn ngưỡng & Promotion Gate** | Tự chọn ngưỡng trên `val` = **`0,60`** (không chạm `test`); Promotion Gate kiểm soát đồng thời `macro_f1 >= prod` và `ham_specificity >= 0,95` |
| **Serving & Hot-Reload** | Artifact **`461,4 KB`**, Online p50 **`3,56 ms`** (~242 tin/s), Batch 50 p50 **`16,58 ms`** (~2.655 tin/s), hỗ trợ **`POST /reload`** không downtime, **0% raw SMS trong log** |
| **Kiểm thử, Coverage & CI/CD** | **`ruff`** 0 lỗi · **`pre-commit`** 6/6 PASS · **`pytest`** **50/50 PASS** (`48` fast offline `1,44s`) · tổng độ phủ mã **`78,1%`** (`api.py` `98,4%`, `preprocess.py` `96,5%`) · **Docker build + 7 endpoint smoke test PASS** |
| **Giám sát Drift 3 lớp** | KS 2 mẫu 5 đặc trưng + Chi-square 3 lớp: Test thường **`0/5` drift** ($p_{\chi^2}=0,9993$) · Smishing Surge **`5/5` drift** ($D_{\text{KS}}=0,249\text{–}0,440$, $p<10^{-4}$) |

---

## 3. Thành viên Thực hiện

| Họ tên | MSSV | Nhánh chính | Phạm vi phụ trách |
| :--- | :---: | :--- | :--- |
| **Khổng Lê Cường** | `20260095E` | `feat/cuong-env` | Môi trường, cấu hình chung, kiến trúc Pipeline, tổng hợp `README.md` & bộ báo cáo |
| **Ngô Việt Bắc** | `20260102E` | `feat/bac-data-train` | Đa nguồn dữ liệu (`data.py`), tiền xử lý 2 tầng (`preprocess.py`), mô hình & đánh giá 3 lớp (`model.py`, `evaluate.py`, `train.py`), Registry/Promotion Gate |
| **Nguyễn Thế Anh** | `20260266E` | `feat/anh-api-docker` | Serving FastAPI 7 endpoint + `POST /reload` (`api.py`), `Dockerfile`, `docker-compose.yml`, Prometheus/Grafana |
| **Hà Ngọc Huy** | `20260084E` | `feat/huy-test-ci` | Bộ 50 bài kiểm thử (`tests/`), Drift Detection 3 lớp (`drift.py`), xuất báo cáo tự động & CI/CD 2 job (`.github/workflows/ci.yaml`) |
