# Tài Liệu Thiết Kế & Đánh Giá: Cơ Chế Ưu Tiên Online — Tự Động Chuyển Sang Offline Khi Mất Mạng (Online-First Failover)

> **Mục đích tài liệu:** Phân tích đầy đủ **10 tình huống thực tế** có thể xảy ra khi triển khai cơ chế *"có mạng dùng Online (`sms_v2`), mất mạng / timeout tự động chuyển sang Offline (chỉ dự đoán)"*, kèm khuyến nghị thiết kế cụ thể để bạn **đọc, chỉnh sửa và chốt phương án** trước khi viết code.
> **Trạng thái:** `DRAFT — CHỜ REVIEW & CHỈNH SỬA`

---

## 1. Kiến Trúc Tổng Thể & Máy Trạng Thái Circuit Breaker

### 1.1 Sơ đồ luồng định tuyến (Failover Router)

```mermaid
flowchart LR
    CLIENT["Ứng dụng / Client<br/>POST /predict · /predict/batch"] --> ROUTER["Failover Router<br/>(Smart Gateway / SDK cục bộ)<br/>Timeout + Circuit Breaker"]

    ROUTER -->|"1. Mặc định (CLOSED)<br/>Connect <= 1s · Read <= 1.5s"| ONLINE["Online API (sms_v2)<br/>• Model mới nhất<br/>• AutoDriftMonitor (N req -> Warning)<br/>• Prometheus + Grafana v2"]

    ROUTER -->|"2. Fallback (Timeout / Mất mạng / 5xx / OPEN)<br/>Độ trễ ~4ms cục bộ"| OFFLINE["Offline Local Fallback<br/>• Offline API cục bộ (:8000)<br/>  HOẶC nạp trực tiếp model.joblib<br/>• Chỉ dự đoán, không drift"]

    ONLINE -. "Response + served_by='online'" .-> CLIENT
    OFFLINE -. "Response + served_by='offline' + fallback_reason" .-> CLIENT
```

### 1.2 Máy trạng thái Circuit Breaker (Tránh đứng chờ timeout trên mọi request)

```mermaid
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> OPEN : Lỗi/Timeout liên tiếp >= 3 lần\n(failure_threshold = 3)
    OPEN --> HALF_OPEN : Hết thời gian hồi cooldown\n(30s -> 60s -> 120s backoff)
    HALF_OPEN --> CLOSED : Probe GET /health thành công\nliên tiếp 2 lần (success_threshold = 2)
    HALF_OPEN --> OPEN : Probe thất bại / timeout\n(tăng cooldown backoff)
```

---

## 2. Phân Tích Chi Tiết 10 Trường Hợp Thực Tế & Khuyến Nghị Xử Lý

### Trường hợp 1 — Request Timeout khi mạng chập chờn hoặc Online bị treo
- **Dấu hiệu:** Đã mở được kết nối TCP nhưng Online không trả response trong thời gian quy định (`ReadTimeout` / `TimeoutException`).
- **Rủi ro nếu làm đơn giản:** Nếu chỉ bắt `timeout` rồi fallback mà không có Circuit Breaker, thì khi mạng mất hẳn 10 phút, **mọi request** đều phải đứng chờ hết timeout (vd 2s) → p95 tăng gấp **500×** (từ `4 ms` lên `2.004 ms`).
- **Khuyến nghị (P0 — Bắt buộc):**
  - Tách riêng **connect timeout = `1.0s`** và **read timeout = `1.5s`** cho `/predict`, **`4.0s`** cho `/predict/batch` (vì thực tế Online chỉ mất `3.5–17 ms`).
  - Quá thời gian → hủy request Online, chuyển ngay sang Offline, gắn `served_by="offline"`, `fallback_reason="timeout"`, và tăng bộ đếm lỗi của Circuit Breaker.
- **Đánh giá của bạn:** `[ ] Đồng ý` · `[ ] Đổi ngưỡng timeout thành: ____ s`

---

### Trường hợp 2 — Mất mạng hoàn toàn / Tắt Wi-Fi / DNS lỗi / Online tắt hẳn
- **Dấu hiệu:** Lỗi `ConnectError`, `ConnectionRefusedError`, `socket.gaierror` (DNS fail), `Network is unreachable` — trả về **ngay trong 5–50 ms**, **KHÔNG phải `TimeoutError`**.
- **Rủi ro nếu chỉ bắt `timeout`:** Request sẽ văng lỗi `500` ra ngoài thay vì tự chuyển sang Offline!
- **Khuyến nghị (P0 — Bắt buộc):**
  - Bắt trọn nhóm ngoại lệ kết nối (`httpx.TimeoutException`, `httpx.ConnectError`, `httpx.NetworkError`, `httpx.RemoteProtocolError`) → chuyển sang Offline **tức thì (fail-fast)** không phải chờ hết timeout.
  - Gắn `fallback_reason="connect_error"`.
- **Đánh giá của bạn:** `[ ] Đồng ý` · `[ ] Chỉnh sửa: ____`

---

### Trường hợp 3 — Có mạng bình thường nhưng Online gặp lỗi phía server (`HTTP 5xx` / `429`)
- **Dấu hiệu:** Online trả `500 Internal Server Error`, `502 Bad Gateway`, `503 Service Unavailable` (đang restart/thiếu model), `504 Gateway Timeout`, hoặc `429 Too Many Requests` (quá tải).
- **Rủi ro:** Người dùng bị lỗi dù bản Offline cục bộ đang sẵn sàng phục vụ.
- **Khuyến nghị (P0 — Bắt buộc):**
  - Coi mọi mã **`5xx`, `408`, `429`** là trạng thái Online không khả dụng → tự động chuyển sang Offline (`fallback_reason="http_5xx"` hoặc `"http_429"`) và tính vào bộ đếm lỗi Circuit Breaker.
- **Đánh giá của bạn:** `[ ] Đồng ý` · `[ ] Chỉnh sửa: ____`

---

### Trường hợp 4 — Lỗi dữ liệu đầu vào từ Client (`HTTP 400 / 422`)
- **Dấu hiệu:** Client gửi tin nhắn rỗng `""`, toàn khoảng trắng `"   "`, vượt quá `5.000` ký tự, hoặc batch > `256` tin → Online trả `422 Unprocessable Entity`.
- **Rủi ro nếu fallback nhầm:** Vừa tốn thêm 1 lượt gọi Offline (Offline cũng sẽ trả `422`), vừa cộng oan vào bộ đếm lỗi làm Circuit Breaker mở mạch sang Offline dù mạng vẫn khỏe!
- **Khuyến nghị (P0 — Bắt buộc):**
  - **TUYỆT ĐỐI KHÔNG fallback với các lỗi `4xx`** (trừ `408 Request Timeout` và `429 Too Many Requests`).
  - Trả thẳng mã `400`/`422` về client và giữ nguyên trạng thái `CLOSED` (Online).
- **Đánh giá của bạn:** `[ ] Đồng ý` · `[ ] Chỉnh sửa: ____`

---

### Trường hợp 5 — Mất mạng kéo dài (Long Outage) & Hiệu ứng chậm dây chuyền
- **Dấu hiệu:** Mất Internet/LAN liên tục trong nhiều phút hoặc nhiều giờ.
- **Rủi ro:** Nếu không có Circuit Breaker, hệ thống gửi 1.000 tin nhắn sẽ mất thêm hàng chục phút chờ timeout vô ích.
- **Khuyến nghị (P0 — Bắt buộc):**
  - Sau **`failure_threshold = 3`** lần lỗi/timeout liên tiếp → chuyển sang **`OPEN` (chạy thẳng 100% Offline, độ trễ ~4 ms, 0 ms chờ Online)**.
  - Dùng **Exponential Backoff** cho thời gian chờ thăm dò: `30s → 60s → 120s` (trần `120s`), tránh spam kết nối khi mạng đứt lâu.
  - Gắn `fallback_reason="circuit_open"`.
- **Đánh giá của bạn:** `[ ] Đồng ý` · `[ ] Đổi ngưỡng failure_threshold / cooldown: ____`

---

### Trường hợp 6 — Mạng chập chờn bật/tắt liên tục (Flapping)
- **Dấu hiệu:** Wi-Fi/4G yếu, lúc được 1 gói tin rồi lại rớt 3 gói tin.
- **Rủi ro:** Nếu vừa thấy 1 lần thành công đã đóng mạch ngay về Online, hệ thống sẽ giật cục liên tục giữa Online ↔ Offline.
- **Khuyến nghị (P1 — Rất nên làm):**
  - Áp dụng **Hysteresis**: ở trạng thái `HALF-OPEN`, chạy probe nhẹ `GET /health` (timeout `1.0s`) theo chu kỳ ngắn; chỉ quay hẳn về `CLOSED` (Online) khi thành công liên tiếp **`success_threshold = 2`** lần.
  - Probe nên chạy ở **background task** để request thật của người dùng không phải gánh độ trễ thăm dò!
- **Đánh giá của bạn:** `[ ] Đồng ý` · `[ ] Chỉnh sửa: ____`

---

### Trường hợp 7 — Có mạng lại nhưng Model Offline bị cũ hơn Online (Model Version Skew)
- **Dấu hiệu:** Máy B chạy Offline suốt 1 tuần; trong lúc đó Máy A đã train + promote model mới (`run_id` khác, `threshold` khác). Khi có mạng lại, cùng 1 tin nhắn nhưng lúc Online và lúc Offline có thể cho kết quả hơi khác nhau.
- **Khuyến nghị (Chọn 1 trong 2 mức độ):**
  - **Mức 1 (P1 — Gọn nhẹ, khuyến nghị làm trước):** Khi probe `/health` hoặc `/model` thấy Online hồi phục, so sánh `online.run_id` vs `offline.run_id` → phơi cờ `offline_model_stale: true/false` trên endpoint `/status` và gauge Prometheus `sms_offline_model_stale` để kỹ sư biết cần cập nhật bundle mới.
  - **Mức 2 (P2 — Tự động đồng bộ nâng cao):** Tự tải `sms-model.zip` từ Online (bắt buộc xác thực `--expected-sha256` lấy từ API `/model` qua HTTPS/LAN tin cậy) → gọi `install_model_bundle` → gọi `POST /reload` lên Offline API.
- **Đánh giá của bạn:** `[ ] Chọn Mức 1 (cảnh báo stale)` · `[ ] Chọn Mức 2 (tự sync model)`

---

### Trường hợp 8 — Online phản hồi chậm bất thường nhưng chưa chạm timeout (Slow Degradation)
- **Dấu hiệu:** Online mất `1.2–1.4s` mỗi request (trong khi bình thường chỉ `4 ms`), chưa chạm ngưỡng `read_timeout = 1.5s`.
- **Khuyến nghị (P1 — Đơn giản & hiệu quả):**
  - Không cần xây bộ đo moving-average latency phức tạp ở phiên bản đầu; chỉ cần giữ `read_timeout` đủ chặt (**`1.5s`** cho `/predict` — đã gấp >200× tốc độ thật `4 ms`) là đủ bảo vệ trải nghiệm người dùng mà không cắt nhầm khi mạng tốt.
- **Đánh giá của bạn:** `[ ] Đồng ý` · `[ ] Muốn thêm ngưỡng chuyển sang Offline nếu p95 > ___ ms`

---

### Trường hợp 9 — Cả Online LẪN Offline đều lỗi (Double Failure) hoặc Offline chưa bật từ đầu
- **Dấu hiệu:** Mất mạng (Online không tới được) ĐỒNG THỜI dịch vụ Offline local bị tắt, thiếu `model.joblib`, hoặc gặp lỗi.
- **Rủi ro:** Nếu không cảnh báo sớm lúc khởi động, đến khi mất mạng thật mới phát hiện Offline không chạy → sập hoàn toàn.
- **Khuyến nghị (P0 — Bắt buộc):**
  - **Startup check:** Khi Router khởi động, kiểm tra ngay cả Online lẫn Offline; ghi log `WARNING` rõ ràng nếu Offline chưa sẵn sàng (nhưng vẫn cho chạy nếu Online sống).
  - **Double Failure:** Trả về **`503 Service Unavailable`** với JSON minh bạch nêu rõ cả `online_error` và `offline_error`, tuyệt đối **không trả nhãn đoán bừa** (`ham`/`spam` giả).
- **Đánh giá của bạn:** `[ ] Đồng ý` · `[ ] Chỉnh sửa: ____`

---

### Trường hợp 10 — Khoảng trống Drift trong thời gian chạy Offline (Drift Blind Spot)
- **Dấu hiệu:** Khi mất mạng và fallback sang Offline, toàn bộ request trong khoảng thời gian đó không đi qua Online nên `AutoDriftMonitor` trên Online không ghi nhận phân bố traffic lúc mất mạng.
- **Khuyến nghị (P2 — Đúng tinh thần kiến trúc đã thống nhất):**
  - Theo nguyên tắc đã chốt (*"con offline chỉ xử lý dự đoán thôi, không chạy drift"*), **KHÔNG nên** xây cơ chế đồng bộ ngược log drift từ Offline lên Online ở giai đoạn này để giữ bản Offline nhẹ, không lưu file log phình to, không phức tạp hóa hệ thống.
  - Thay vào đó, chỉ ghi nhận trên Router chỉ số Prometheus `sms_failover_requests_total{backend="online|offline", reason=...}` và `sms_failover_circuit_state` (`0=CLOSED, 1=HALF_OPEN, 2=OPEN`) để dashboard biết tỷ lệ traffic đã fallback sang Offline.
- **Đánh giá của bạn:** `[ ] Đồng ý (không sync log drift từ Offline)` · `[ ] Muốn lưu buffer ẩn danh để đồng bộ lại khi có mạng`

---

## 3. Lựa Chọn Hình Thức Cài Đặt Offline Fallback (Chọn 1 trong 2)

| Tiêu chí | **Phương án A (Khuyến nghị): Smart Gateway + In-Process Local Model** | **Phương án B: Smart Gateway → 2 API tách rời (Online HTTP + Offline HTTP)** |
|---|---|---|
| **Cách hoạt động** | Router chạy trên máy local: gọi HTTP tới Online API (`ONLINE_API_URL`); khi lỗi/timeout thì gọi thẳng `joblib` model nạp sẵn trong RAM của chính Router. | Router gọi HTTP tới Online API (`http://<IP-A>:8001`); khi lỗi/timeout thì gọi HTTP sang container Offline API (`http://localhost:8000`). |
| **Ưu điểm** | • Nhanh nhất (~3 ms, bỏ qua 1 hop HTTP).<br>• Chỉ cần quản lý **1 tiến trình/container** trên máy B.<br>• Không thể xảy ra chuyện "Router sống nhưng Offline container chết". | • Tách biệt tuyệt đối Router và Offline API.<br>• Tận dụng y nguyên container `docker-compose.offline.yml` đang chạy trên máy B. |
| **Nhược điểm** | Router phải chứa sẵn `scikit-learn` & nạp `models/model.joblib` (`~461 KB`, rất nhẹ). | Thêm 1 container + 1 hop HTTP local trên máy B. |
| **Khuyến nghị** | **Tốt nhất cho thực tế triển khai gọn nhẹ** (vẫn có thể hỗ trợ cả `OFFLINE_API_URL` lẫn `OFFLINE_MODEL_PATH` qua cấu hình!). | Phù hợp nếu muốn demo rõ ràng 2 container Online & Offline riêng biệt trên Docker Desktop. |

> **Đề xuất tối ưu:** Thiết kế `FailoverRouter` hỗ trợ **cả 2 chế độ qua biến môi trường** (`OFFLINE_API_URL` cho Phương án B, hoặc `OFFLINE_MODEL_PATH` cho Phương án A) — bạn muốn demo kiểu nào chỉ cần đổi 1 biến môi trường, không phải sửa code!

---

## 4. Hợp Đồng Phản Hồi & Cấu Hình Đề Xuất (Bản Nháp Để Bạn Duyệt)

### 4.1 Response JSON bổ sung minh bạch trạng thái định tuyến
```json
{
  "label": "smishing",
  "confidence": 0.9912,
  "threat_probability": 0.9965,
  "probabilities": { "ham": 0.0035, "spam": 0.0053, "smishing": 0.9912 },
  "model_name": "logreg",
  "latency_ms": 4.21,
  "served_by": "offline",
  "fallback_reason": "timeout"
}
```

### 4.2 Tham số mặc định đề xuất trong `conf/config.yaml` (mục `failover:`)
```yaml
failover:
  online_api_url: "http://192.168.1.20:8001"
  offline_api_url: "http://localhost:8000"   # hoặc dùng offline_model_path: models/model.joblib
  connect_timeout_seconds: 1.0
  read_timeout_seconds: 1.5
  batch_read_timeout_seconds: 4.0
  failure_threshold: 3
  success_threshold: 2
  cooldown_seconds: 30.0
  max_cooldown_seconds: 120.0
  health_probe_timeout_seconds: 1.0
```

### 4.3 Bảng Tóm Tắt Quyết Định Cần Bạn Chốt Trước Khi Code

| # | Quyết định | Khuyến nghị mặc định | Lựa chọn của bạn |
|---|---|---|---|
| **1** | Các điều kiện kích hoạt chuyển sang Offline | Timeout + ConnectError/DNS + HTTP `5xx`/`408`/`429` (**KHÔNG** fallback cho `400`/`422`) | `[ ] Đồng ý` / `[ ] Khác:` |
| **2** | Circuit Breaker (`3` lỗi → `OPEN` `30s..120s`, `2` probe `/health` OK → `CLOSED`) | Bật mặc định | `[ ] Đồng ý` / `[ ] Khác:` |
| **3** | Kiểu chạy Offline Fallback | Hỗ trợ cả 2 (`OFFLINE_API_URL` & `OFFLINE_MODEL_PATH`), mặc định cho demo 2 container là `OFFLINE_API_URL` | `[ ] A (In-process)` / `[ ] B (HTTP)` / `[ ] Cả hai` |
| **4** | Model Version Skew khi có mạng lại | Mức 1 (cảnh báo `offline_model_stale`), mở rộng Mức 2 sau | `[ ] Mức 1` / `[ ] Mức 2` |
| **5** | Drift Blind Spot lúc chạy Offline | Không sync log drift từ Offline (chỉ đếm metric failover) | `[ ] Đồng ý` / `[ ] Muốn sync buffer` |
