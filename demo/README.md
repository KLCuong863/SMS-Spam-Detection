# Tập Test Demo Thuyết Trình (`demo/`)

Thư mục này chứa tập dữ liệu kiểm thử độc lập (**30 mẫu SMS mới hoàn toàn**, **0% trùng lặp** với `train.csv` / `val.csv` / `test.csv`) dùng cho phần demo trực tiếp khi thuyết trình.

## Nội dung

- `demo_test.csv`: **30 mẫu cân bằng 3 lớp** (`10 ham`, `10 spam`, `10 smishing`), định dạng chuẩn `label,text` (tương thích trực tiếp với cả đánh giá batch lẫn cơ chế nạp `data/incoming/*.csv`).
- `demo_api_payloads.json`: Payload JSON dựng sẵn để copy-paste trực tiếp vào Swagger UI (`http://localhost:8000/docs`) cho `POST /predict` và `POST /predict/batch`.

## Kết quả kiểm chứng trên mô hình production (`logreg`, `threshold=0.60`)

- **Độ chính xác:** `30/30` (`100.0%`)
- **Trùng lặp với tập train/val/test:** `0/30` (`0%`)
- **Tỷ lệ lọt `smishing` sang `ham`:** `0/10` (`0%`)

## Lệnh Demo nhanh

### 1. Chạy đánh giá nhanh toàn bộ 30 mẫu từ `demo/demo_test.csv` qua API đang chạy (`:8000`)

**Linux / macOS / Git Bash:**
```bash
python - <<'EOF'
import json, urllib.request, pandas as pd

df = pd.read_csv("demo/demo_test.csv")
req = urllib.request.Request(
    "http://localhost:8000/predict/batch",
    data=json.dumps({"texts": df["text"].tolist()}).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    out = json.loads(resp.read().decode("utf-8"))

preds = [p["label"] for p in out["predictions"]]
correct = sum(t == p for t, p in zip(df["label"], preds))
print(f"Model: {out['model_name']} | Latency: {out['latency_ms']} ms | Accuracy: {correct}/{len(df)}")
for i, (t, p, item) in enumerate(zip(df["label"], preds, out["predictions"]), 1):
    print(f"{i:2d}. true={t:8s} pred={p:8s} threat={item['threat_probability']:.3f}")
EOF
```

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
