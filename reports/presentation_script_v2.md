# Kịch Bản Thuyết Trình Bản Cập Nhật `sms_v2` (So Với `sms_v1`)

> **Mục tiêu bài trình bày:** Trình bày rõ ràng những nâng cấp trọng tâm của **`sms_v2`** so với **`sms_v1`** — tập trung vào **luồng xử lý, giá trị vận hành, kết quả kiểm chứng, điểm mạnh & điểm yếu khách quan**, **không đi sâu đọc từng dòng code**.
> **Thời lượng gợi ý:** **7 – 9 phút** trình bày + **2 phút** demo trực tiếp + **3 – 5 phút** Q&A.
> **Tài liệu gốc đối chiếu:** [docs/CHANGELOG_V1_TO_V2.md](../docs/CHANGELOG_V1_TO_V2.md) & [docs/SYSTEM_ARCHITECTURE_V2.md](../docs/SYSTEM_ARCHITECTURE_V2.md).

---

## Tổng Quan Cấu Trúc 7 Slide & Phân Bổ Thời Gian

| Slide | Chủ đề chính | Thời lượng | Thông điệp cốt lõi cần người nghe nhớ |
|---|---|---:|---|
| **Slide 1** | Mở đầu: Từ `v1` đến `sms_v2` — Vì sao phải nâng cấp? | 1,0 phút | `v1` đã phân loại tốt, nhưng vận hành thật còn 3 điểm nghẽn: Drift phải chạy tay, chưa có cảnh báo sớm/chi tiết nguyên nhân, và nâng cấp dễ đụng môi trường `v1`. |
| **Slide 2** | Bức tranh thay đổi tổng thể `v1 → sms_v2` | 1,0 phút | 4 trụ cột nâng cấp của `sms_v2`: **Auto-Drift**, **Quan sát 11 panel + Alert Warning**, **Cô lập chạy song song `v1`/`v2`**, và **Kiểm thử A→Z (61 tests) + CI 9 API**. |
| **Slide 3** | Luồng 1: Giám sát & Phát hiện Drift Tự Động Cập Nhật | 1,5 phút | Không cần gõ lệnh tay — hệ thống tự kiểm tra theo số lượng request & định kỳ, chống báo giả, bảo vệ quyền riêng tư 0% SMS gốc và bắn cảnh báo Warning trên Grafana. |
| **Slide 4** | Luồng 2: Cập nhật mô hình có kiểm soát & Cô lập song song `v1` / `v2` | 1,5 phút | Drift chỉ là cảnh báo (không tự train mù); cập nhật mô hình chỉ chạy khi có nhãn mới qua Promotion Gate → tự nạp nóng; cụm `v2` chạy song song không ảnh hưởng cụm `v1`. |
| **Slide 5** | Luồng 3: Kết quả Kiểm chứng Thực tế & CI/CD mở rộng | 1,5 phút | 61/61 bài test A→Z xanh, 6 container (3 `v1` + 3 `v2`) chạy song song thật, tự bắt Smishing Surge `0 → 1` và tự hồi phục `1 → 0`, CI smoke test đủ 9 endpoints. |
| **Slide 6** | Đánh giá khách quan: Điểm Mạnh & Điểm Yếu của `sms_v2` | 1,5 phút | Nhìn thẳng cả ưu điểm nổi bật lẫn giới hạn thực tế (Concept Drift ngữ nghĩa, chưa nối kênh gửi alert ra ngoài, chưa có Cloud CD). |
| **Slide 7** | Hướng mở rộng tiếp theo & Kết bài | 1,0 phút | Lộ trình mở rộng thực tế & mời Q&A. |

---

## Kịch Bản Chi Tiết Từng Slide & Lời Thoại Tự Nhiên

---

### Slide 1 — Mở đầu: Vì sao cần nâng cấp từ `v1` lên `sms_v2`? *(~1 phút)*

- **Hiển thị trên slide:** 3 hạn chế vận hành của `v1`:
  1. **Giám sát bị động:** `v1` muốn biết có bị Drift hay không phải mở terminal chạy tay → dễ bỏ sót đợt tấn công Smishing mới.
  2. **Thiếu cảnh báo & chi tiết nguyên nhân:** `v1` chỉ có 1 cờ `0/1` tổng quát, chưa có rule cảnh báo tự động và không chỉ rõ đặc trưng nào đang bất thường.
  3. **Rủi ro khi nâng cấp & cập nhật model:** `v1` chỉ có 1 cụm container mặc định, dễ đè lên môi trường cũ khi thử nghiệm bản mới, và phải gọi nạp nóng thủ công.
- **Lời thoại gợi ý:**
  > "Xin chào thầy và các bạn. Ở phiên bản `v1`, hệ thống SMS Spam & Smishing 3 lớp của nhóm đã hoàn thiện phần huấn luyện, Promotion Gate và API phục vụ khá ổn định. Tuy nhiên, khi đặt vào kịch bản vận hành thực tế, nhóm nhận ra **3 điểm nghẽn lớn**:
  >
  > Thứ nhất, khâu phát hiện trôi dữ liệu (*Drift*) ở `v1` vẫn phải chạy tay bằng lệnh — nếu không có người chủ động chạy thì dashboard đứng yên mãi mãi. Thứ hai, khi có bất thường, hệ thống chưa tự bắn cảnh báo Warning và chưa tách rõ nguyên nhân. Thứ ba, khi muốn nâng cấp lên phiên bản mới hoặc cập nhật mô hình có nhãn mới, cần cơ chế cô lập hoàn toàn để không làm gián đoạn hệ thống cũ.
  >
  > Đó chính là lý do nhóm xây dựng bản cập nhật **`sms_v2`**."

---

### Slide 2 — Bức tranh nâng cấp tổng thể: `v1` vs `sms_v2` *(~1 phút)*

- **Hiển thị trên slide:** Bảng so sánh rút gọn 4 trụ cột:
  - **Phát hiện Drift:** Chạy tay bằng CLI → **Tự động cập nhật (kích hoạt kép + 4 lớp chống nhiễu + lưu lịch sử)**.
  - **Quan sát & Cảnh báo:** 5 panel Grafana, 5 chỉ số Prometheus → **11 panel, 14+ chỉ số + Alert Warning tự động**.
  - **Vận hành & Nâng cấp:** 1 cụm duy nhất (`:8000/:19090/:3000`) → **Cô lập hoàn toàn `v2` (`:8001/:19091/:3001`, `monitoring_v2/`) chạy song song với `v1`**, kèm watcher theo dõi dữ liệu nhãn mới & tự nạp nóng.
  - **Kiểm chứng & CI/CD:** 50 tests, smoke test 7 API → **61 tests A→Z (gồm bộ demo 30 mẫu), CI truyền đủ artifacts & smoke test 9 API**.
- **Lời thoại gợi ý:**
  > "Nhìn tổng thể, `sms_v2` giữ nguyên lõi phân loại 3 lớp đang đạt kết quả tốt của `v1`, và tập trung nâng cấp mạnh **4 trụ cột vận hành**: tự động hóa hoàn toàn khâu giám sát Drift, mở rộng quan sát & cảnh báo sớm, cô lập tuyệt đối môi trường chạy song song để nâng cấp an toàn, và mở rộng kiểm thử tự động lên 61 bài test A→Z."

---

### Slide 3 — Luồng 1: Giám sát & Phát hiện Drift Tự Động Cập Nhật *(~1,5 phút)*

- **Hiển thị trên slide:** Sơ đồ luồng 5 bước đọc từ trái sang phải:
  `Traffic SMS đổ vào API` → `Trích 5 chỉ số ẩn danh (0% nội dung SMS gốc)` → `Bộ kích hoạt kép (Đủ 50 tin mới HOẶC mỗi 60 giây) + 4 lớp bảo vệ (≥ 30 mẫu, giãn cách 10s, bỏ qua nếu không đổi, khóa chống chạy chồng)` → `Kiểm định thống kê 3 lớp & ghi nguyên tử + lưu lịch sử` → `Cập nhật 11 panel Grafana & bắn cảnh báo Warning`
- **Lời thoại gợi ý:**
  > "Nâng cấp trung tâm của `sms_v2` là **luồng giám sát Drift tự động**. Khi có tin nhắn gửi vào API, hệ thống vẫn giữ nguyên tắc bảo mật cao nhất là **tuyệt đối không lưu nội dung tin nhắn gốc**, chỉ trích xuất 5 đặc trưng số ẩn danh như độ dài, tỷ lệ chữ số, chữ hoa, có link hay không.
  >
  > Điểm khác biệt hoàn toàn so với `v1` nằm ở cơ chế **kích hoạt kép chạy ngầm**: hệ thống tự động kiểm tra ngay khi có thêm **50 tin nhắn mới** — giúp phát hiện đợt tấn công Smishing chỉ trong vài giây — đồng thời vẫn kiểm tra định kỳ mỗi **60 giây** khi lưu lượng thấp.
  >
  > Để tránh báo động giả và không làm chậm suy luận, nhóm đặt **4 lớp bảo vệ**: chỉ chạy khi đủ tối thiểu **30 mẫu**, có thời gian hồi **10 giây**, tự bỏ qua khi không có dữ liệu mới, và chạy nền không chặn request `/predict`. Mọi kết quả được ghi theo kiểu nguyên tử, lưu lại lịch sử theo thời gian và đẩy lên **11 biểu đồ Grafana kèm cảnh báo Warning**. Nhờ tách rõ *trôi đặc trưng* và *lệch tỷ lệ 3 nhãn*, người vận hành nhìn vào là biết ngay nguyên nhân bất thường."

---

### Slide 4 — Luồng 2: Cập nhật mô hình có kiểm soát & Cô lập chạy song song `v1` / `v2` *(~1,5 phút)*

- **Hiển thị trên slide:** 2 nửa song song:
  - **Bên trái — Nguyên tắc an toàn khi có Drift:** `Drift Warning (Chỉ cảnh báo, KHÔNG tự train mù)` → `Kỹ sư bổ sung dữ liệu có nhãn thật vào data/incoming/` → `Watcher tự phát hiện & huấn luyện lại` → `Cổng kiểm duyệt Promotion Gate đa tiêu chí` → `Tự nạp nóng (Hot-Reload) không downtime`.
  - **Bên phải — Cô lập tuyệt đối `v1` và `v2`:**
    - Cụm `v1`: cổng `8000 / 19090 / 3000`, `monitoring/` (5 panel gốc).
    - Cụm `v2`: cổng `8001 / 19091 / 3001`, mạng riêng, image `v2` riêng, `monitoring_v2/` (11 panel + Alert), file log/drift `*_v2` riêng.
- **Lời thoại gợi ý:**
  > "Một nguyên tắc rất quan trọng trong MLOps là: *khi thấy Drift thì không được tự động huấn luyện lại ngay bằng nhãn dự đoán*, vì dữ liệu thực tế lúc đó chưa có nhãn đúng — tự train lại sẽ gây vòng lặp sai lệch làm hỏng mô hình.
  >
  > Trong `sms_v2`, Drift chỉ phát **cảnh báo sớm (Warning)**. Việc huấn luyện lại chỉ được kích hoạt khi có **dữ liệu đã gán nhãn mới** đưa vào thư mục đầu vào; mô hình mới vẫn phải vượt qua Promotion Gate đa tiêu chí rồi mới tự động gửi tín hiệu nạp nóng lên API mà không cần khởi động lại container.
  >
  > Đồng thời, để quá trình nâng cấp lên `v2` không ảnh hưởng hệ thống `v1` đang chạy, nhóm tách biệt toàn bộ tên container, image, mạng, dải cổng (đồng thời né dải cổng `9081–9180` hay bị Windows khóa), thư mục dashboard và file log giữa `v1` và `v2`. Cả hai phiên bản chạy song song trên cùng một máy để đối chiếu trực tiếp."

---

### Slide 5 — Luồng 3: Kết quả Kiểm chứng Thực tế & CI/CD Mở Rộng *(~1,5 phút)*

- **Hiển thị trên slide:** 4 con số kiểm chứng thật:
  1. **61 / 61 bài kiểm thử tự động A→Z PASS** (~2,5 giây) — gồm kiểm chứng E2E trọn luồng, hợp đồng Compose/Monitoring và bộ demo 30 mẫu chưa từng thấy.
  2. **6 container chạy song song thành công** (3 container `v1` + 3 container `v2` trên cùng máy, 0 xung đột).
  3. **Kiểm chứng sống Auto-Drift trên container `v2`:** Gửi đợt 55 tin lừa đảo → tự động chuyển **DRIFT (`1`)** không cần gõ lệnh; sau đó gửi 575 tin thực tế bình thường → tự động hồi phục về **OK (`0`)**, trong khi `v1` bên cạnh hoàn toàn không bị tác động.
  4. **CI/CD 2 Job nâng cấp:** Job `test` truyền cả `models/` lẫn `reports/` sang Job `docker` (không train lại) và smoke test sống đủ **9 API endpoints** + kiểm chứng chỉ số Auto-Drift mới.
- **Lời thoại gợi ý:**
  > "Mọi nâng cấp đều đã được nhóm kiểm chứng thực tế. Bộ kiểm thử tự động đã nâng từ 50 lên **61 bài test từ A đến Z** và pass 100%.
  >
  > Khi dựng song song **6 container** của `v1` và `v2` cùng lúc và bắn thử 55 tin nhắn lừa đảo vào `v2`, hệ thống lập tức tự bật cảnh báo Drift lên 1 trên Prometheus và Grafana; và khi đổ lại 575 tin thực tế bình thường, hệ thống tự hồi phục về 0 — hoàn toàn tự động không cần gõ một lệnh nào, còn cụm `v1` vẫn giữ nguyên trạng thái ban đầu. Trên GitHub Actions, Job `docker` cũng đã mở rộng lên smoke test đủ **9 endpoint** từ đúng artifact do Job `test` tạo ra."

---

### Slide 6 — Đánh giá khách quan: Điểm Mạnh & Điểm Yếu của `sms_v2` *(~1,5 phút)*

- **Hiển thị trên slide:** Bảng 2 cột súc tích:

| Điểm Mạnh nổi bật | Điểm Yếu & Hạn chế thực tế |
|---|---|
| 1. **Giám sát Drift & cảnh báo hoàn toàn tự động** nhưng vẫn đảm bảo **0% nội dung SMS gốc** bị lộ ra đĩa. | 1. **Giới hạn với Concept Drift thuần ngữ nghĩa:** KS-test trên 5 đặc trưng số khó phát hiện tin lừa đảo ngắn gọn có hình thức y hệt tin `ham`. |
| 2. **An toàn vận hành nhiều lớp:** Drift không tự train mù; cập nhật qua Promotion Gate + ghi nguyên tử + tự cắt gọn log. | 2. **Alert mới dừng ở giao diện Grafana:** chưa gắn kênh gửi thông báo ra ngoài (Telegram/Slack/Email). |
| 3. **Nâng cấp không gián đoạn:** Tách biệt hoàn toàn `v1` và `v2` để chạy song song đối chiếu (né cả dải cổng bị Windows khóa). | 3. **Chưa tối ưu chạy đa worker (`--workers > 1`):** khi mở rộng nhiều worker cần tách Auto-Drift sang sidecar container riêng. |
| 4. **Gọn nhẹ thuần CPU, kiểm chứng A→Z:** 61/61 test chạy ~2,5s; CI smoke test sống 9 endpoints. | 4. **Chưa có Cloud CD:** GitHub Actions mới dừng ở kiểm chứng container & artifacts, chưa tự deploy lên server từ xa. |

- **Lời thoại gợi ý:**
  > "Nhìn một cách khách quan, `sms_v2` có 4 điểm mạnh rõ rệt: tự động hóa hoàn toàn khâu giám sát nhưng bảo mật tuyệt đối quyền riêng tư; quy trình cập nhật mô hình có cổng kiểm duyệt chặt chẽ; cô lập tuyệt đối giúp nâng cấp không gián đoạn; và bộ kiểm thử gọn nhẹ chạy thuần CPU.
  >
  > Song song đó, nhóm cũng thẳng thắn nhìn nhận 4 hạn chế cần tiếp tục cải thiện: đặc trưng số chưa bắt tốt dạng lừa đảo đổi ngữ nghĩa tinh vi; cảnh báo Grafana chưa nối ra Telegram/Email; kiến trúc đa worker cần tách worker drift thành sidecar riêng; và CI hiện chưa có bước tự động đẩy lên máy chủ cloud."

---

### Slide 7 — Hướng mở rộng tiếp theo & Kết bài *(~1 phút)*

- **Hiển thị trên slide:** 3 hướng nâng cấp thực tế:
  1. Theo dõi thêm phân phối **độ tự tin (`confidence` / entropy)** để phát hiện sớm Concept Drift ngữ nghĩa.
  2. Gắn **Webhook Alerting** (Telegram/Slack) + bổ sung **Job 3 CD** (push GHCR + auto-deploy) & quét CVE (`pip-audit`/`trivy`).
  3. Tích hợp dữ liệu SMS **tiếng Việt** qua `data/incoming/` và mở rộng tiền xử lý đa ngữ.
- **Lời thoại gợi ý:**
  > "Trong giai đoạn tiếp theo, nhóm định hướng bổ sung theo dõi độ tự tin để bắt Concept Drift ngữ nghĩa, nối cảnh báo Grafana ra Telegram/Slack, thêm bước quét bảo mật và phát hành tự động trên CI, đồng thời mở rộng dữ liệu SMS tiếng Việt.
  >
  > Tóm lại, `sms_v2` đã đưa dự án từ một pipeline huấn luyện–phục vụ cơ bản sang một hệ thống **giám sát chủ động, nâng cấp an toàn không gián đoạn và kiểm chứng tự động A→Z**. Em xin cảm ơn thầy và các bạn đã lắng nghe, rất mong nhận được câu hỏi và góp ý ạ!"

---

## Phụ Lục A — Gợi Ý Demo Sống Nhanh (2 Phút, Không Đụng Code)

1. **Chứng minh `v1` và `v2` chạy song song độc lập (20 giây):**
   - Mở Docker Desktop (hoặc `docker ps`) chỉ 6 container: 3 container `v1` (`:8000/:19090/:3000`) và 3 container `v2` (`:8001/:19091/:3001`).
2. **Xem Dashboard `v1` vs `v2` (40 giây):**
   - Mở `http://localhost:3000` (Grafana `v1`, 5 panel gốc nguyên vẹn).
   - Mở `http://localhost:3001` (Grafana `v2`, 11 panel + Alert rule Warning).
3. **Demo Auto-Drift tự cập nhật (60 giây):**
   - Mở Swagger UI `http://localhost:8001/docs` → gọi thử `GET /drift` và `GET /drift/history` cho thấy lịch sử tự ghi nhận quá trình `DRIFT (1) → OK (0)` mà không cần gõ lệnh CLI.

---

## Phụ Lục B — 4 Câu Hỏi Phản Biện Thường Gặp (Q&A) & Gợi Ý Trả Lời

1. **Hỏi:** *Tại sao khi hệ thống phát hiện Drift lại không tự động huấn luyện lại mô hình luôn cho tiện?*
   **Đáp:** Vì các tin nhắn đi qua API chưa có nhãn đúng (ground truth). Tự lấy kết quả dự đoán của chính mô hình để train lại sẽ tạo vòng lặp sai lệch (*confirmation bias*). Do đó Drift chỉ phát cảnh báo sớm (Warning), còn việc train lại chỉ kích hoạt khi có dữ liệu đã gán nhãn thật đưa vào `data/incoming/` và phải vượt qua Promotion Gate.

2. **Hỏi:** *Làm sao nhóm chắc chắn bản `v2` không làm hỏng hay đè lên bản `v1` đang chạy?*
   **Đáp:** Nhóm tách biệt toàn bộ 5 lớp: tên project Compose riêng (`sms-spam-v2`), tên container riêng, tag image riêng (`v2`), dải cổng host riêng (`8001/19091/3001` — né dải `9081–9180` bị Windows khóa), và tách hẳn thư mục `monitoring_v2/` cùng file log/drift `*_v2`. Thực tế 6 container của cả 2 bản đã chạy song song ổn định.

3. **Hỏi:** *Hệ thống xử lý quyền riêng tư tin nhắn người dùng như thế nào khi theo dõi Drift?*
   **Đáp:** Áp dụng nguyên tắc *Privacy-by-Design*: tuyệt đối **0% nội dung SMS gốc** được lưu vào log, file tham chiếu, báo cáo drift hay lịch sử drift — chỉ lưu 5 chỉ số thống kê ẩn danh và có bài test tự động khẳng định không rò rỉ chuỗi bí mật ra đĩa.

4. **Hỏi:** *Chạy Auto-Drift ngầm ngay trong API có làm chậm tốc độ dự đoán `/predict` không?*
   **Đáp:** Không, vì phép kiểm định KS/Chi-square chỉ mất ~10 ms và được đẩy sang luồng nền riêng (`asyncio.to_thread`), kết hợp 4 lớp bảo vệ (`min_samples=30`, `cooldown=10s`, no-op skip khi không có log mới, và khóa single-flight không chạy chồng lấn).
