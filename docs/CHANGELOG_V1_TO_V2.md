# Nhật Ký Cập Nhật Chi Tiết: `sms_v2` Có Gì Mới So Với `v1`?

> **Đối chiếu:** `v1` (`feat/cuong-env` @ `49d6a9f` / `origin/main` trước khi merge `sms_v2`) ⟶ **`sms_v2`** (sau khi tích hợp **Auto-Updating Drift**, **Cô lập cụm Container v2**, **Retrain Watcher**, **Triển khai Offline/LAN** từ `feat/huy-offline-model-transfer` và bộ kiểm thử **77 tests A→Z**).

---

## 1. Bảng So Sánh Tổng Quan `v1` vs `sms_v2`

| Hạng mục | Phiên bản `v1` (`49d6a9f`) | Phiên bản `sms_v2` (Hiện tại) | Giá trị nâng cấp thực tế |
|---|---|---|---|
| **Phát hiện Drift** | Chỉ chạy **thủ công** bằng lệnh CLI, ghi đè file không nguyên tử, không có ngưỡng mẫu tối thiểu, không lưu lịch sử. | **Tự động cập nhật hoàn toàn** (kích hoạt kép: mỗi `50` tin nhắn mới hoặc mỗi `60s`), có 3 lớp chống nhiễu (`min_samples=30`, `cooldown=10s`, bỏ qua khi không có dữ liệu mới), ghi nguyên tử không lỗi đọc, lưu lịch sử theo thời gian, tự cắt gọn log. | Phát hiện ngay đợt tấn công Spam/Smishing mới mà không cần người trực gõ lệnh, tránh báo động giả khi lưu lượng ít. |
| **Cảnh báo & Quan sát (Grafana/Prometheus)** | **5 panel** Grafana, chỉ có **1 cờ Drift tổng**, **chưa có cảnh báo tự động (Alerting)**. | **11 panel** Grafana (tách riêng trong `monitoring_v2/`), **14+ chỉ số Prometheus** (tách rõ Feature Drift vs Label Shift, % đặc trưng trôi, p-value từng đặc trưng, số mẫu cửa sổ) + **Alert Warning tự động**. | Biết chính xác *vì sao* bị drift và nhận cảnh báo sớm tự động, đồng thời giữ nguyên 100% dashboard v1 cũ. |
| **API phục vụ** | **7 endpoints:** `/health`, `/model`, `/reload`, `/predict`, `/predict/batch`, `/metrics`, `/drift`. | **9 endpoints:** giữ nguyên 7 endpoint cũ + thêm **`POST /drift/check`** (kiểm tra tức thì) và **`GET /drift/history`** (xem lịch sử drift ẩn danh); chống lỗi 500 nếu file báo cáo hỏng. | Dễ kiểm tra chủ động, dễ truy vết lịch sử, tăng độ bền vận hành. |
| **Cô lập môi trường chạy** | 1 cụm container mặc định (`:8000` / `:19090` / `:3000`). | Tách thành **3 cụm hoàn toàn độc lập**:<br>• **v1:** `:8000` / `:19090` / `:3000` (`monitoring/`)<br>• **v2 Online:** `:8001` / `:19091` / `:3001` (`monitoring_v2/`, log/drift `*_v2`)<br>• **Offline:** `sms-spam-offline` (port tham số hóa, tránh cổng `9090` bị Windows khóa). | Nâng cấp và chạy thử v2 song song ngay cạnh v1 mà không làm gián đoạn hệ thống cũ. |
| **Cập nhật mô hình an toàn** | Chạy tay train rồi gọi tay `POST /reload`. | Bổ sung **tự gọi `POST /reload`** sau khi vượt Promotion Gate (tùy chọn cấu hình) + **Watcher theo dõi thư mục `data/incoming/`** khi có dữ liệu đã gán nhãn mới *(tuyệt đối không tự retrain mù khi chỉ có drift)*. | Giữ nguyên tắc an toàn MLOps (drift chỉ là Warning), đồng thời khép kín quy trình cập nhật khi có nhãn thật. |
| **Triển khai Offline / LAN (từ `feat/huy-offline-model-transfer`)** | **Chưa có.** Máy triển khai phải có Internet để kéo image & build. | **Đầy đủ luồng đóng gói & triển khai cho Máy B không cần Internet:** LAN Docker Registry (`:1111`) + HTTP File Server (`:2222`) + đóng gói `sms-model.zip` kiểm chứng **SHA-256** (có `--expected-sha256` & chặn Zip Bomb) + chế độ **thuần dự đoán** (`DRIFT_AUTO_ENABLED=false`, `REQUEST_LOG_PATH=""`). | Đưa mô hình sang máy nội bộ không có Internet an toàn, đa kiến trúc (`amd64` + `arm64`), sau khi cài có thể ngắt hẳn mạng vẫn chạy dự đoán bình thường. |
| **Bộ dữ liệu Demo chưa từng thấy (từ PR #11)** | Chưa có. | Tích hợp `demo/demo_test.csv` (30 mẫu 3 lớp chưa từng thấy) & `demo/demo_api_payloads.json`. | Thuận tiện demo trực tiếp và kiểm chứng nhanh. |
| **Kiểm thử tự động & CI/CD** | **50 tests** (7 file), CI kiểm 1 Compose và 7 endpoints. | **77 tests A→Z** (11 file), CI xác thực cả 2 file Compose (`v2` & `offline`) và smoke test đủ **9 endpoints** trên container v2. | Độ tin cậy cao, kiểm chứng tự động trọn luồng từ dữ liệu đến online auto-drift và offline transfer. |

---

## 2. Chi Tiết Phần Triển Khai Offline / LAN Trong `sms_v2`

Phần Offline/LAN được tích hợp từ nhánh `feat/huy-offline-model-transfer` và đã được gia cố thêm nhiều lớp an toàn trong `sms_v2`:

### 2.1 Luồng xử lý từ Máy A (có Internet) sang Máy B (không Internet)
1. **Đóng gói trên Máy A:**
   - Dựng Docker Registry nội bộ trên LAN tại cổng **`1111`** (`scripts/start_lan_registry.sh`).
   - Build & đẩy 3 Docker image đa kiến trúc (`linux/amd64` + `linux/arm64`) lên Registry nội bộ, đồng thời đóng gói `models/model.joblib` kèm `manifest.json` (kích thước + mã băm SHA-256) thành `sms-model.zip`, gom chung với cấu hình Compose/monitoring thành gói gọn `deployment-assets.tar.gz` và in sẵn mã SHA-256 ngoài băng (`scripts/export_offline_deployment.sh`).
   - Mở HTTP File Server nội bộ trên cổng **`2222`** (`scripts/serve_lan_deployment.sh`) trong lúc Máy B tải gói cài đặt.
2. **Cài đặt & Vận hành trên Máy B (không cần Internet):**
   - Tải `install.sh` và `deployment-assets.tar.gz` qua LAN (`:2222`), kiểm tra kết nối Registry (`:1111`), pull đúng 3 image phù hợp kiến trúc máy (`scripts/install_offline_deployment.sh`).
   - Xác thực chặt chẽ `sms-model.zip` (đúng 2 file, đúng kích thước, chống Zip Bomb giữa stream, khớp SHA-256 / `--expected-sha256`), rồi thay nguyên tử (`os.replace`) vào `models/model.joblib` — nếu lỗi thì dừng ngay và **không làm hỏng model cũ**.
   - Khởi chạy cụm `sms-spam-offline` với `--pull never`, Grafana tắt kiểm tra update/plugin qua mạng, **tắt Auto-Drift (`DRIFT_AUTO_ENABLED=false`) và tắt ghi log (`REQUEST_LOG_PATH=""`)** để Máy B chạy **thuần dự đoán**, kể cả khi rút hẳn mạng LAN sau khi cài xong.
3. **Cập nhật riêng model sau này:** Chỉ cần chuyển file `sms-model.zip` mới (qua LAN hoặc USB), chạy lệnh cài kiểm SHA-256 rồi gọi `POST /reload` — không cần chuyển lại Docker image.

### 2.2 Các lỗi thực tế đã được vá khi gộp bản Offline vào `sms_v2`
1. **Tắt Auto-Drift & Log trên container Offline** (`docker-compose.offline.yml`) để đúng vai trò *"chỉ dự đoán, không drift"* và không phình đĩa.
2. **Tránh xung đột cổng `9090` trên Windows Hyper-V:** tham số hóa `API_PORT` (`8000`), `PROMETHEUS_PORT` (`19090`), `GRAFANA_PORT` (`3000`) trong cả Compose và script cài đặt.
3. **Sửa lỗi `CRLF` cho WSL2/Linux:** bổ sung `.gitattributes` ép `*.sh` dùng `LF`, chuẩn hóa 4 script và lọc `\r` khi đọc `.env`.
4. **Gia cố bảo mật chuyển giao model:** thêm chặn Zip Bomb ngay trong lúc giải nén, thêm tùy chọn xác thực ngoài băng `--expected-sha256`, và in SHA-256 của toàn bộ gói cài đặt ở cuối bước export.
5. **Bổ sung kiểm thử & tài liệu:** tạo `tests/test_model_transfer.py` (15 tests), `tests/test_e2e_v2.py` (5 tests E2E) và hoàn thiện [lan-deployment-guide.md](lan-deployment-guide.md) đúng cổng `1111`/`2222`.

---

## 3. Đánh Giá Khách Quan: Điểm Mạnh & Điểm Yếu Của `sms_v2`

### 3.1 Điểm mạnh
- **Tự động hóa trọn vẹn khâu giám sát (không phụ thuộc chạy tay):** Auto-Drift tự nhận biết đợt tấn công Smishing Surge và tự hồi phục về trạng thái bình thường khi lưu lượng ổn định trở lại, đồng thời đảm bảo **0% nội dung SMS gốc** bị lưu ra đĩa.
- **Tách bạch vai trò rõ ràng & an toàn vận hành:** Online lo dự đoán + giám sát Drift Warning + quản trị phiên bản; Offline lo thuần dự đoán không cần Internet; Drift chỉ cảnh báo chứ không tự train mù gây hỏng mô hình.
- **Nâng cấp không gián đoạn (Zero-Impact Migration):** Cụm v2 (`:8001` / `:19091` / `:3001`, `monitoring_v2/`) đã được kiểm chứng chạy song song cùng cụm v1 (`:8000` / `:19090` / `:3000`, `monitoring/`) với 6 container hoạt động độc lập hoàn toàn.
- **Độ tin cậy kiểm chứng cao trên CPU nhẹ:** 77/77 bài kiểm thử tự động A→Z chạy trong ~2,8 giây; kiểm chứng chống giả mạo SHA-256, chống Zip Bomb, chống rò rỉ dữ liệu 3 tập.

### 3.2 Điểm yếu & Hạn chế cần nhìn nhận thẳng thắn
- **Triển khai Offline hiện vẫn cần mạng LAN ở bước cài lần đầu** (để pull 3 Docker image từ Registry Máy A); nếu máy cô lập 100% không có cả LAN (chỉ có USB) thì phải bổ sung bước `docker save` / `docker load`.
- **Bảo mật kênh LAN ở mức môi trường tin cậy (lab/nội bộ):** HTTP Registry (`:1111`) và HTTP File Server (`:2222`) chưa bật TLS và chưa có xác thực tài khoản (`htpasswd`), cần tắt file server ngay sau khi cài xong hoặc nâng cấp TLS/Auth nếu triển khai ngoài phòng lab.
- **Chưa có kiểm thử thực tế trên 2 máy LAN vật lý riêng biệt** (mới xác thực cú pháp, Compose, 77 unit/E2E tests và 6 container song song trên cùng host).
- **Chưa tự động chuyển mạch (Failover) khi đang chạy Online bị mất mạng giữa chừng:** Hiện bản Online và bản Offline vận hành độc lập; tài liệu thiết kế cơ chế **Ưu tiên Online — Tự động chuyển sang Offline theo Timeout & Circuit Breaker** đã được chuẩn bị sẵn tại [ONLINE_OFFLINE_FAILOVER_DESIGN.md](ONLINE_OFFLINE_FAILOVER_DESIGN.md) để làm bước mở rộng tiếp theo.
