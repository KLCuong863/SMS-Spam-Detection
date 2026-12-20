# Tập Test Demo Thuyết Trình (`demo/`)

Thư mục này chứa tập dữ liệu kiểm thử độc lập (**30 mẫu SMS mới hoàn toàn**, **0% trùng lặp** với `train.csv` / `val.csv` / `test.csv`) dùng cho phần demo trực tiếp khi thuyết trình.

## Nội dung

- `run_demo.py`: Script chạy demo 1 lệnh duy nhất (`python demo/run_demo.py`) — tự kiểm tra `/model`, bắn toàn bộ 30 mẫu lên `POST /predict/batch`, in bảng kết quả + latency + dòng log ẩn danh mới nhất (chỉ dùng Python stdlib, không cần cài thêm thư viện).
- `demo_test.csv`: **30 mẫu cân bằng 3 lớp** (`10 ham`, `10 spam`, `10 smishing`), định dạng chuẩn `label,text` (tương thích trực tiếp với cả đánh giá batch lẫn cơ chế nạp `data/incoming/*.csv`).
- `demo_api_payloads.json`: Payload JSON dựng sẵn để copy-paste trực tiếp vào Swagger UI (`http://localhost:8000/docs`) cho `POST /predict` và `POST /predict/batch`.

## Kết quả kiểm chứng trên mô hình production (`logreg`, `threshold=0.60`)

- **Độ chính xác:** `30/30` (`100.0%`)
- **Trùng lặp với tập train/val/test:** `0/30` (`0%`)
- **Tỷ lệ lọt `smishing` sang `ham`:** `0/10` (`0%`)

## Lệnh Demo nhanh

### 1. Chạy toàn bộ 30 mẫu qua API bằng 1 lệnh duy nhất (Khuyên dùng khi thuyết trình)

```bash
python demo/run_demo.py
```

*(Nếu API chạy ở port/host khác: `python demo/run_demo.py --url http://localhost:8000`)*

### 2. Gọi thử 3 lớp đơn lẻ (`POST /predict`)

**PowerShell:**
```powershell
# HAM
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body '{"text": "Hey, are we still meeting for lunch at noon near the library?"}'

# SPAM
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body '{"text": "WINNER! Free ringtone voucher for your mobile! Reply WIN to 85069 now. 150p/msg."}'

# SMISHING
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body '{"text": "URGENT! Your bank account has been suspended due to unusual activity. Verify immediately at http://bit.ly/verify-bank-now"}'
```

**curl (Linux / macOS):**
```bash
curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"text": "URGENT! Your bank account has been suspended due to unusual activity. Verify immediately at http://bit.ly/verify-bank-now"}' | python -m json.tool
```

### 3. Demo Batch (`POST /predict/batch`) trên Swagger UI

Mở `http://localhost:8000/docs` → chọn `POST /predict/batch` → **Try it out** → dán phần `batch_predict_payload` trong `demo/demo_api_payloads.json` → **Execute**.
