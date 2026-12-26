# Hướng Dẫn Triển Khai SMS Spam Detection Qua LAN (Offline Máy B)

> Tài liệu hướng dẫn triển khai API (chế độ **chỉ dự đoán**, không chạy drift), model `model.joblib`, Prometheus và Grafana từ **Máy A** (có Internet lần đầu) sang **Máy B** (không cần Internet, chỉ kết nối LAN tới Máy A).
> **Đồng bộ theo mã nguồn mới nhất trên `sms_v2`:** Registry mặc định cổng **`1111`**, HTTP File Server mặc định cổng **`2222`**, Prometheus mặc định cổng **`19090`** (tránh dải `9081–9180` bị Windows Hyper-V khóa).

---

## 1. Luồng Tổng Quan

```text
Máy A (có Internet lần đầu, build & phát hành)        Máy B (không cần Internet)
┌────────────────────────────────────────────┐        ┌────────────────────────────────────┐
│ models/model.joblib                        │        │ Docker Desktop (Linux containers)  │
│ Dockerfile + source API                    │        │ curl + tar + Bash (WSL2/Linux/Mac) │
│ Prometheus + Grafana images                │        │                                    │
└─────────────────────┬──────────────────────┘        └─────────────────┬──────────────────┘
                      │                                                 │
         Registry HTTP :1111  ◄────────── pull 3 images ────────────────┤
         File server HTTP :2222 ─────── install.sh + assets.tar.gz ────►│
                                                                        │
                                               Verify SHA-256 model ZIP │
                                               docker compose up -d     │
                                               API :8000 (chỉ dự đoán)  │
                                               Prometheus :19090        │
                                               Grafana :3000            │
```

- **Cổng `1111` (`REGISTRY_PORT`):** Docker Registry v2 chứa 3 image đa kiến trúc (`linux/amd64`, `linux/arm64`).
- **Cổng `2222` (`LAN_FILE_PORT`):** HTTP File Server phát `install.sh` và `deployment-assets.tar.gz` (model ZIP + Compose + cấu hình monitoring).
- **Sau khi cài xong:** Tắt file server trên Máy A; Máy B có thể **ngắt hẳn cả LAN lẫn Internet** và vẫn dự đoán 100% offline (`--pull never`, `DRIFT_AUTO_ENABLED=false`, `REQUEST_LOG_PATH=""`, Grafana tắt kiểm tra update/plugin).

---

## 2. Cấu Hình Docker `insecure-registries` (Trên Cả Máy A & Máy B)

Mở **Docker Desktop → Settings → Docker Engine** (hoặc `/etc/docker/daemon.json` trên Linux), thêm IP LAN của Máy A kèm cổng `1111`, rồi chọn **Apply & Restart**:

```json
{
  "insecure-registries": ["192.168.1.20:1111"]
}
```

> **Lưu ý bảo mật:** Chỉ dùng HTTP Registry trong mạng LAN tin cậy; không mở cổng `1111`/`2222` ra Internet; tắt `serve_lan_deployment.sh` ngay sau khi Máy B cài xong.

---

## 3. Chạy Trên Máy A (Build & Phát Hành)

*(Nếu chạy trên Windows bằng Git Bash thay vì WSL2, chạy trước: `export MSYS_NO_PATHCONV=1` và `export PYTHON=.venv/Scripts/python.exe`.)*

```bash
# Bước 1: Bật Docker Registry nội bộ trên cổng 1111
bash scripts/start_lan_registry.sh

# Bước 2: Build/push 3 image (amd64 + arm64) & đóng gói model/config
# Ghi lại mã SHA-256 được in ra ở cuối lệnh để đối chiếu trên Máy B!
REGISTRY_HOST=192.168.1.20:1111 bash scripts/export_offline_deployment.sh

# Bước 3: Mở HTTP File Server trên cổng 2222 (giữ mở trong lúc Máy B cài)
bash scripts/serve_lan_deployment.sh
```

---

## 4. Chạy Trên Máy B (Cài Đặt & Kiểm Chứng)

Mở Terminal Bash (Linux/macOS hoặc Ubuntu/WSL2 trên Windows):

```bash
# Tải installer (nên kiểm tra lại sha256sum /tmp/sms-lan-install.sh khớp với Máy A)
curl -fsS http://192.168.1.20:2222/install.sh -o /tmp/sms-lan-install.sh
bash /tmp/sms-lan-install.sh http://192.168.1.20:2222
```

Kiểm chứng dịch vụ sau khi cài (có thể đổi cổng qua `API_PORT`, `PROMETHEUS_PORT`, `GRAFANA_PORT`):

```bash
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/model
curl -fsS -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"URGENT! Verify your bank account now at http://bit.ly/verify"}'
curl -fsS http://localhost:19090/-/ready
curl -fsS http://localhost:3000/api/health
```

---

## 5. Cập Nhật Riêng Model (Không Cần Đẩy Lại Docker Image)

```bash
# Trên Máy A (chạy được thẳng PowerShell/CMD hoặc Bash)
python -m spam_detection.model_transfer export \
  --model models/model.joblib \
  --bundle sms-model.zip

# Chép sms-model.zip sang Máy B (qua LAN hoặc USB), xác thực SHA-256 ngoài băng & hot-reload:
python -m spam_detection.model_transfer install \
  --bundle sms-model.zip \
  --destination models/model.joblib \
  --expected-sha256 <SHA256_TU_MAY_A>

curl -X POST http://localhost:8000/reload
```
