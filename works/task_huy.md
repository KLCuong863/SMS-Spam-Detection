# Công việc: Kiểm thử và CI

**Người phụ trách:** Hà Ngọc Huy (20260084E)
**Nhánh:** `feat/huy-test-ci`

## Mục tiêu

Bộ test đủ tin cậy để bắt lỗi khi thay đổi code. CI tự động chạy đầy đủ với mọi PR, và nhánh `main` được bảo vệ.

## File sở hữu

- `tests/conftest.py`
- `tests/test_data.py`
- `tests/test_model.py`
- `tests/test_api.py`
- `.github/workflows/ci.yaml`
- Branch protection trên GitHub (Settings → Rules)

## Các bước

### 1. `conftest.py`
- Fixture `small_df`: khoảng 100 dòng, cột `label` và `text`, tỷ lệ spam ~15%, có tin chứa "free", "prize", "call now" và tin bình thường. Không phụ thuộc dữ liệu thật.
- Fixture `trained_pipeline`: fit `build_pipeline("logreg", cfg)` trên `small_df`.

### 2. `test_data.py`
- `load_data` trên file thật trả 5.574 dòng. Đánh dấu `@pytest.mark.slow` và skip nếu chưa có file.
- Nhãn chỉ thuộc `{"ham", "spam"}`.
- `split` với `small_df`: tổng số dòng không đổi, tỷ lệ spam train và test chênh dưới 0,05.
- `split` với cùng seed: hai lần gọi cho kết quả giống nhau.

### 3. `test_model.py`
- Với `logreg` và `naive_bayes`:
  - `fit` không lỗi,
  - `predict` trả đúng số phần tử, nhãn thuộc {`ham`, `spam`}.
- `predict_proba`: giá trị trong [0, 1], mỗi hàng cộng lại bằng 1.

### 4. `test_api.py`
- Dùng `fastapi.testclient.TestClient`.
- Nếu `models/model.joblib` không có: skip với lý do rõ, hoặc tạo artifact tạm trong `tmp_path` và monkeypatch đường dẫn.
- `GET /health` trả 200 và có trường `status`.
- `POST /predict` với tin hợp lệ trả 200, đúng ba trường, `spam_probability` trong [0, 1].
- `POST /predict` với `{"text": ""}` và `{"text": "   "}` trả 422.
- `POST /predict` thiếu trường `text` trả 422.

### 5. `.github/workflows/ci.yaml`

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: pip
      - run: pip install -r requirements.txt && pip install -e .
      - run: ruff check . && ruff format --check .
      - run: python -m spam_detection.data
      - run: pytest -v
      - run: python -m spam_detection.train
      - uses: actions/upload-artifact@v4
        with:
          name: reports
          path: reports/
      - uses: actions/upload-artifact@v4
        with:
          name: model
          path: models/

  docker:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/download-artifact@v4
        with:
          name: model
          path: models/
      - run: docker build -t sms-spam-api .
      - name: Smoke test
        run: |
          docker run -d --name api -p 8000:8000 sms-spam-api
          sleep 5
          curl -f http://localhost:8000/health
          docker stop api
```

Lưu ý:
- Job `docker` dùng artifact `model` từ job `test`, không train lại.
- Tên workflow là `CI`, badge trong README phải trỏ đúng tên này.

### 6. Branch protection
Settings → Rules → Rulesets → tạo rule cho `main`:
- Require a pull request before merging, 1 approval.
- Require status checks to pass: `test`, `docker`.
- Require conversation resolution before merging.

### 7. Kiểm chứng
- Mở một PR thử với thay đổi nhỏ, xác nhận CI chạy đủ các bước.
- Cố ý làm một test fail, xác nhận CI đỏ và không merge được. Sửa lại sau đó.

## Tiêu chí hoàn thành

- [ ] `pytest -v` pass trên máy local và trên CI.
- [ ] PR thử có CI xanh, không merge được khi chưa approve.
- [ ] Branch protection đã bật.
- [ ] Badge trong README hiển thị đúng.

## Phối hợp

- Phụ thuộc `data.py`, `model.py` (Bắc) và `api.py` (Anh). Nếu chưa có, viết test theo hợp đồng giao diện trong `00_nguyen_tac_chung.md`, chỉnh lại sau.
- Báo nhóm ngay khi CI đỏ.
