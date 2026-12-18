# Nguyên tắc làm việc chung – SMS Spam Detection (IT5414)

Áp dụng cho cả 4 thành viên. Đọc trước khi bắt đầu bất kỳ công việc nào.

## 1. Quy trình nhánh và Pull Request

- Mỗi người làm trên nhánh riêng:
  - `feat/cuong-env`
  - `feat/bac-data-train`
  - `feat/anh-api-docker`
  - `feat/huy-test-ci`
- Không push trực tiếp vào `main`. Mọi thay đổi đi qua Pull Request.
- PR cần:
  - ít nhất 1 approval từ thành viên khác,
  - CI xanh (job `test` và `docker` đều pass),
  - không còn conversation chưa resolve.
- Pull `main` ít nhất mỗi ngày một lần để tránh conflict.

## 2. Trước khi mở PR

Chạy trên máy local:

```bash
ruff check .
ruff format --check .
pytest -v
```

Không mở PR nếu một trong ba lệnh trên không pass.

## 3. Quy ước commit

- Commit nhỏ, mỗi commit là một việc logic.
- Message tiếng Anh, ngắn gọn, động từ ở đầu:
  - `add stratified split in data.py`
  - `fix empty text validation in api`
- Không commit với message chung chung như `update`, `fix bug`.

## 4. Không được commit

- Dữ liệu thô: `data/`
- Model đã train: `models/`
- Kết quả Hydra: `outputs/`
- Biến môi trường và key: `.env`, file chứa `WANDB_API_KEY`

Nếu lỡ commit file nhạy cảm, báo nhóm ngay. Không tự ý force push lên `main`.

## 5. Hợp đồng giao diện giữa các module

Để làm song song, cả nhóm dùng đúng các tên hàm và cấu trúc dữ liệu dưới đây. Ai muốn thay đổi phải báo nhóm trước khi sửa.

| Module | Hàm / cấu trúc | Đầu vào → Đầu ra |
|---|---|---|
| `data.py` | `download(raw_dir)` | → đường dẫn `data/raw/SMSSpamCollection` |
| `data.py` | `load_data(path)` | → DataFrame, cột `label` (`ham`/`spam`), `text` |
| `data.py` | `split(df, test_size, seed)` | → `(train_df, test_df)`, stratified theo `label` |
| `model.py` | `build_pipeline(name, cfg)` | `name` ∈ {`logreg`, `naive_bayes`} → `sklearn.Pipeline` |
| `evaluate.py` | `evaluate(y_true, y_pred, y_proba=None)`, `threshold_sweep(...)` | → dict 9 trường (`precision`, `recall`, `f1`, `specificity`, `accuracy`, `roc_auc`, `pr_auc`, `log_loss`, `confusion_matrix`) & bảng quét ngưỡng |
| `registry.py` / `promote.py` | `get_production`, `set_production`, `evaluate_and_promote` | Ghi nguyên tử `models/registry/production.json` + chỉ promote nếu đạt `min_delta` |
| `drift.py` | `extract_text_features`, `detect_feature_drift`, `detect_label_shift`, `run_drift_check` | Kiểm định KS + Chi-square trên metadata ẩn danh → `reports/drift_latest.json` |
| `train.py` | lưu candidate & chạy promotion gate | Cập nhật `models/model.joblib` (nếu promote), xuất `reports/evaluation_report.md` & `reports/reference_features.csv` |
| `api.py` | `GET /health`, `GET /model`, `GET /metrics`, `GET /drift` | Trạng thái dịch vụ, thông tin registry, chỉ số Prometheus & trạng thái drift |
| `api.py` | `POST /predict`, `POST /predict/batch` | `{"text"}` → `{"label", "spam_probability", "model_name", "latency_ms"}`; batch 1–256 tin |

## 6. Số liệu chuẩn để đối chiếu

Seed 42, tập test 1.115 mẫu:

- Logistic Regression: F1 (spam) = 0,9437; precision = 0,9926; recall = 0,8993.
- Naive Bayes: F1 (spam) = 0,9333.

Nếu máy bạn ra số khác, kiểm tra lại seed, phiên bản thư viện và cách chia dữ liệu trước khi báo lỗi.

## 7. Giao tiếp

- Báo nhóm ngay khi CI đỏ hoặc bị chặn bởi phần của người khác.
- Thay đổi hợp đồng giao diện: báo trước trong nhóm, cập nhật bảng ở mục 5.
