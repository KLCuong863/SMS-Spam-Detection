# Công việc: API dự đoán và Docker

**Người phụ trách:** Nguyễn Thế Anh (20260266E)
**Nhánh:** `feat/anh-api-docker`

## Mục tiêu

API dự đoán chạy ổn định, Docker image build và chạy được, đúng hợp đồng giao diện.

## File sở hữu

- `src/spam_detection/api.py`
- `Dockerfile`
- Phần "Chạy API" và "Build và chạy Docker" trong `README.md`

## Các bước

### 1. `api.py`
- Dùng `lifespan` của FastAPI để load `models/model.joblib` **một lần** khi khởi động, lưu vào `app.state`.
- Nếu file không tồn tại: `raise RuntimeError` với thông báo rõ:
  "Chưa có models/model.joblib, hãy chạy `python -m spam_detection.train` trước."
- `GET /health` trả `{"status": "ok", "model_name": "<tên>"}`.
- `POST /predict`:
  - Request: Pydantic model `PredictRequest` với `text: str`. Validator loại chuỗi rỗng hoặc chỉ khoảng trắng (trả 422).
  - Xác suất spam: `pipeline.predict_proba([text])[0][1]`.
  - Nhãn: `spam` nếu xác suất ≥ `threshold` trong artifact, ngược lại `ham`.
  - Response: `{"label", "spam_probability", "model_name"}`, xác suất làm tròn 4 chữ số.
- Không log nội dung tin nhắn ra console.

### 2. `Dockerfile`

```dockerfile
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ ./src/
COPY models/ ./models/
RUN pip install --no-cache-dir -e .

EXPOSE 8000
CMD ["uvicorn", "spam_detection.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

- Sửa code không được làm mất cache của bước `pip install`.
- Nếu `pip install -e .` lỗi trong container, thay bằng `ENV PYTHONPATH=/app/src`.

### 3. Kiểm chứng trên máy local

```bash
docker build -t sms-spam-api .
docker run --rm -p 8000:8000 sms-spam-api
```

Gọi `curl`:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"text": "WINNER!! Claim your free prize now"}'     # kỳ vọng: spam, 200
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"text": "Are we still meeting for lunch?"}'        # kỳ vọng: ham, 200
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"text": ""}'                                       # kỳ vọng: 422
curl http://localhost:8000/health                         # kỳ vọng: 200
```

### 4. Kiểm chứng claim trong README

README khẳng định train trong container cho metric giống local. Chạy:

```bash
docker run --rm \
  -v "$(pwd)/models:/app/models" \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/reports:/app/reports" \
  sms-spam-api python -m spam_detection.train
```

So `reports/metrics.json` với kết quả local. Nếu khác, sửa README (bỏ claim hoặc ghi rõ sai khác).

### 5. Tài liệu API
- Swagger tự sinh tại `/docs` là đủ.
- Gửi Huy schema response để viết `test_api.py`.

## Tiêu chí hoàn thành

- [ ] `docker build` và `docker run` thành công.
- [ ] Bốn lệnh curl trả đúng mã và nội dung.
- [ ] Claim "train trong container" đã được kiểm chứng hoặc đã sửa.

## Phối hợp

- Cần `models/model.joblib` từ Bắc. Nếu chưa có, dùng bản train local tạm thời.
- Gửi Huy schema response sớm nhất có thể.
