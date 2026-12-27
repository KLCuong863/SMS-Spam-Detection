# Nhật Ký Cập Nhật Chi Tiết: `sms_v2` Có Gì Mới So Với `sms_v1`?

> **Đối chiếu:** `sms_v1` (`c3c5037`, bản v1 sau PR #11) ⟶ **`sms_v2`** — tập trung trọn vẹn vào **Auto-Updating Drift**, **Grafana 11 Panel & Alerting**, **Cô lập cụm Container v2**, **Retrain Watcher / Auto-Reload** và **bộ kiểm thử 61 tests A→Z**.

---

## 1. Bảng So Sánh Tổng Quan `sms_v1` vs `sms_v2`

| Hạng mục | Phiên bản `sms_v1` (`c3c5037`) | Phiên bản `sms_v2` (Hiện tại) | Giá trị nâng cấp thực tế |
|---|---|---|---|
| **Phát hiện Drift** | Chỉ chạy **thủ công** bằng lệnh CLI, ghi đè file không nguyên tử, không có ngưỡng mẫu tối thiểu, không lưu lịch sử. | **Tự động cập nhật hoàn toàn** qua `AutoDriftMonitor` (`drift_monitor.py`): kích hoạt kép (`every_n_requests=50` + `interval_seconds=60`), 4 lớp bảo vệ (`min_samples=30`, `cooldown=10s`, no-op skip, single-flight lock), ghi nguyên tử `os.replace`, lưu lịch sử `drift_history.jsonl`, tự cắt gọn log `trim_request_log`, hỗ trợ CLI `--watch`. | Phát hiện ngay đợt tấn công Spam/Smishing mới mà không cần người trực gõ lệnh, tránh báo động giả khi lưu lượng ít và không làm chậm `/predict`. |
| **Cảnh báo & Quan sát (Grafana/Prometheus)** | **5 panel** Grafana (`monitoring/`), chỉ có **1 cờ Drift tổng**, **chưa có cảnh báo tự động (Alerting)**. | **11 panel** Grafana (tách riêng trong `monitoring_v2/`), **14+ chỉ số Prometheus** (tách rõ Feature Drift vs Label Shift, % đặc trưng trôi, p-value & KS từng đặc trưng, số mẫu cửa sổ) + **Unified Alerting (`severity: warning`)**. | Biết chính xác *vì sao* bị drift và nhận cảnh báo sớm tự động, đồng thời giữ nguyên 100% dashboard `v1` cũ. |
| **API phục vụ** | **7 endpoints:** `/health`, `/model`, `/reload`, `/predict`, `/predict/batch`, `/metrics`, `/drift`. | **9 endpoints:** giữ nguyên 7 endpoint cũ + thêm **`POST /drift/check`** (kiểm tra tức thì) và **`GET /drift/history`** (xem lịch sử drift ẩn danh `limit=1..500`); bọc lỗi đọc file JSON trên `/metrics` & `/drift`. | Dễ kiểm tra chủ động, dễ truy vết lịch sử, tăng độ bền vận hành (không lỗi 500 nếu file báo cáo gián đoạn). |
| **Cô lập môi trường chạy** | 1 cụm container mặc định (`sms-spam-detection`, `:8000` / `:19090` / `:3000`). | Tách thành **2 cụm hoàn toàn độc lập**:<br>• **`v1`:** `:8000` / `:19090` / `:3000` (`monitoring/`)<br>• **`v2`:** `sms-spam-v2` (`sms-spam-api:v2`, `:8001` / `:19091` / `:3001`, `monitoring_v2/`, log/drift `*_v2`). | Nâng cấp và chạy thử `v2` song song ngay cạnh `v1` mà không làm gián đoạn hệ thống cũ (đồng thời tránh dải cổng `9081–9180` bị Windows Hyper-V khóa). |
| **Cập nhật mô hình an toàn** | Chạy tay train rồi gọi tay `POST /reload`. | Bổ sung **hook `train.reload_api_url`** trong `train.py` (tự gọi `POST /reload` khi vượt Promotion Gate) + **`retrain_watcher.py`** theo dõi `data/incoming/` bằng SHA-256 *(tuyệt đối không tự retrain mù khi chỉ có drift)*. | Giữ vững nguyên tắc an toàn MLOps (drift chỉ là Warning), đồng thời khép kín quy trình cập nhật khi có dữ liệu nhãn thật. |
| **Kiểm thử tự động & CI/CD** | **50 tests** (7 file), CI smoke test 7 endpoints, chỉ truyền `models/` sang Job 2. | **61 tests A→Z** (10 file), CI truyền cả `models/` + `reports/` (có `reference_features.csv`) sang Job 2 và smoke test sống đủ **9 endpoints** + gauge `sms_feature_drift_detected`. | Độ tin cậy cao, kiểm chứng tự động trọn luồng từ làm sạch dữ liệu đến Auto-Drift chạy thật trong container. |

---

## 2. Đánh Giá Khách Quan: Điểm Mạnh & Điểm Yếu Của `sms_v2`

### 2.1 Điểm mạnh
- **Tự động hóa trọn vẹn khâu giám sát (không phụ thuộc chạy tay):** `AutoDriftMonitor` tự nhận biết đợt tấn công Smishing Surge (`0 → 1`) và tự hồi phục (`1 → 0`) khi lưu lượng ổn định trở lại, đảm bảo **0% nội dung SMS gốc** bị lưu ra đĩa.
- **Tách bạch nguyên tắc an toàn MLOps:** Drift chỉ phát cảnh báo sớm (Warning), tuyệt đối không tự train mù; cập nhật mô hình chỉ diễn ra khi có dữ liệu đã gán nhãn mới và vượt qua **Promotion Gate đa tiêu chí**.
- **Nâng cấp không gián đoạn (Zero-Impact Migration):** Cụm `v2` (`:8001` / `:19091` / `:3001`, `monitoring_v2/`) đã được kiểm chứng chạy song song ổn định cùng cụm `v1` (`:8000` / `:19090` / `:3000`, `monitoring/`) với 6 container độc lập hoàn toàn.
- **Gọn nhẹ thuần CPU, kiểm chứng A→Z:** Toàn bộ 61 bài kiểm thử tự động chạy hoàn tất trong ~2,5 giây; CI kiểm thử sống đủ 9 endpoints trong Docker.

### 2.2 Điểm yếu & Hướng mở rộng tiếp theo
- **Độ phủ phát hiện Concept Drift:** KS-test trên 5 đặc trưng số ẩn danh rất nhạy với Smishing Surge nhưng khó bắt các tin lừa đảo đổi ngữ nghĩa mà vẫn giữ hình thức ngắn giống `ham` → hướng mở rộng: theo dõi phân phối độ tự tin (`confidence` / entropy) và đánh giá mẫu gán nhãn định kỳ.
- **Chưa gắn kênh thông báo Alert ra ngoài & Cloud CD:** Grafana Alert mới hiện trên giao diện `:3001` (có thể gắn thêm Webhook Telegram/Slack/Email); GitHub Actions dừng ở mức CI + smoke test container, chưa có Job 3 tự động đẩy lên GHCR/Docker Hub hay cloud server.
- **Chưa test đa worker Uvicorn (`--workers > 1`):** Khi mở rộng nhiều worker API, nên tắt in-process (`DRIFT_AUTO_ENABLED=false`) và chạy 1 sidecar container riêng bằng lệnh sẵn có `python -m spam_detection.drift --watch`.
