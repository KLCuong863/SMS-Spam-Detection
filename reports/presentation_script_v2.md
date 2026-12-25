# Kịch Bản Thuyết Trình Bản Cập Nhật `sms_v2` (So Với `v1`)

> **Mục tiêu bài trình bày:** Trình bày rõ ràng những nâng cấp trọng tâm của **`sms_v2`** so với **`v1`** — tập trung vào **luồng xử lý, giá trị vận hành, kết quả kiểm chứng, điểm mạnh & điểm yếu khách quan**, **không đi sâu đọc từng dòng code**.
> **Thời lượng gợi ý:** **8 – 10 phút** trình bày + **2 phút** demo trực tiếp (tùy chọn) + **3 – 5 phút** Q&A.
> **Tài liệu gốc đối chiếu:** [docs/CHANGELOG_V1_TO_V2.md](../docs/CHANGELOG_V1_TO_V2.md) & [docs/SYSTEM_ARCHITECTURE_V2.md](../docs/SYSTEM_ARCHITECTURE_V2.md).

---

## Tổng Quan Cấu Trúc 8 Slide & Phân Bổ Thời Gian

| Slide | Chủ đề chính | Thời lượng | Thông điệp cốt lõi cần người nghe nhớ |
|---|---|---:|---|
| **Slide 1** | Mở đầu: Từ `v1` đến `sms_v2` — Vì sao phải nâng cấp? | 1,0 phút | `v1` đã phân loại tốt, nhưng vận hành thật còn 3 điểm nghẽn: Drift chạy tay, chưa có cảnh báo sớm, và chưa triển khai được cho máy không có Internet. |
| **Slide 2** | Bức tranh thay đổi tổng thể `v1 → sms_v2` | 1,0 phút | 4 trụ cột nâng cấp của `sms_v2`: **Auto-Drift**, **Cô lập v1/v2**, **Triển khai Offline/LAN**, và **Kiểm thử A→Z (77 tests)**. |
| **Slide 3** | Luồng 1: Giám sát & Phát hiện Drift Tự Động Cập Nhật | 1,5 phút | Không cần gõ lệnh tay — hệ thống tự kiểm tra theo số lượng request & định kỳ, chống báo giả, bảo vệ quyền riêng tư 0% SMS gốc và bắn cảnh báo Warning trên Grafana. |
| **Slide 4** | Luồng 2: Cập nhật mô hình có kiểm soát & Cô lập chạy song song | 1,5 phút | Drift chỉ là cảnh báo (không tự train mù); cập nhật mô hình chỉ chạy khi có nhãn mới qua Promotion Gate; cụm v2 chạy song song không ảnh hưởng cụm v1. |
| **Slide 5** | Luồng 3: Đóng gói & Triển khai Offline qua LAN (Không cần Internet) | 1,5 phút | Máy A phát hành qua 2 kênh nội bộ (Registry + File Server), Máy B xác thực toàn vẹn SHA-256 và vận hành **thuần dự đoán, tắt drift** ngay cả khi mất mạng hoàn toàn. |
| **Slide 6** | Kết quả Kiểm chứng Thực tế (Không chỉ lý thuyết) | 1,0 phút | 77/77 bài test A→Z xanh, 6 container (3 v1 + 3 v2) chạy song song thật, tự bắt Smishing Surge `0 → 1` và tự hồi phục `1 → 0`. |
| **Slide 7** | Đánh giá khách quan: Điểm Mạnh & Điểm Yếu của `sms_v2` | 1,5 phút | Nhìn thẳng cả ưu điểm nổi bật lẫn giới hạn thực tế (LAN lần đầu, bảo mật HTTP lab, chưa test 2 máy vật lý). |
| **Slide 8** | Hướng mở rộng tiếp theo (Online → Offline Failover) & Kết bài | 1,0 phút | Lộ trình tự chuyển mạch Online ↔ Offline bằng Timeout + Circuit Breaker khi mất mạng giữa chừng. |

---

## Kịch Bản Chi Tiết Từng Slide & Lời Thoại Tự Nhiên

---

### Slide 1 — Mở đầu: Vì sao cần nâng cấp từ `v1` lên `sms_v2`? *(~1 phút)*

- **Hiển thị trên slide:** 3 hạn chế vận hành của `v1` đặt cạnh 3 nhu cầu thực tế:
  1. **Giám sát bị động:** `v1` muốn biết có bị Drift hay không phải mở terminal chạy tay → dễ bỏ sót đợt tấn công Smishing mới.
  2. **Thiếu cảnh báo & chi tiết:** `v1` chỉ có 1 con số `0/1` tổng quát, không báo động chủ động và không chỉ rõ đặc trưng nào đang bất thường.
  3. **Phụ thuộc Internet khi triển khai:** `v1` chưa có quy trình đóng gói chuyển sang máy nội bộ không có Internet.
- **Lời thoại gợi ý:**
  > "Xin chào thầy và các bạn. Ở phiên bản `v1`, hệ thống SMS Spam & Smishing 3 lớp của nhóm đã hoàn thiện phần huấn luyện, Promotion Gate và API phục vụ khá ổn định. Tuy nhiên, khi đặt vào kịch bản vận hành thực tế, nhóm nhận ra **3 điểm nghẽn lớn**:
  >
  > Thứ nhất, khâu phát hiện trôi dữ liệu (*Drift*) ở `v1` vẫn phải chạy tay bằng lệnh — nếu không có người chủ động chạy thì dashboard đứng yên mãi mãi. Thứ hai, khi có bất thường, hệ thống chưa có cảnh báo sớm và chưa tách rõ nguyên nhân. Thứ ba, nhiều môi trường thực tế yêu cầu máy chạy dịch vụ không được kết nối Internet, mà `v1` chưa hỗ trợ triển khai Offline.
  >
  > Đó chính là lý do nhóm xây dựng bản cập nhật **`sms_v2`**."

---

### Slide 2 — Bức tranh nâng cấp tổng thể: `v1` vs `sms_v2` *(~1 phút)*

- **Hiển thị trên slide:** Bảng so sánh rút gọn 4 dòng lớn (không ghi tên hàm/code):
  - **Drift & Cảnh báo:** Chạy tay, 5 panel Grafana → **Tự động cập nhật, 11 panel + Alert Warning tự động**.
  - **Vận hành & Nâng cấp:** 1 cụm duy nhất → **Cô lập hoàn toàn v1, v2 và Offline chạy song song không xung đột**.
  - **Triển khai không Internet:** Chưa có → **Đóng gói đa kiến trúc qua LAN + kiểm tra toàn vẹn SHA-256 + chế độ thuần dự đoán**.
  - **Kiểm chứng chất lượng:** 50 test → **77 test tự động từ A đến Z** (gồm cả bảo mật gói model và luồng chạy khép kín).
- **Lời thoại gợi ý:**
  > "Nhìn tổng thể, `sms_v2` không thay đổi thuật toán phân loại lõi đang chạy tốt của `v1`, mà tập trung nâng cấp mạnh **4 trụ cột vận hành**: tự động hóa hoàn toàn khâu giám sát Drift, cô lập môi trường để nâng cấp an toàn, bổ sung luồng triển khai Offline không cần Internet, và mở rộng kiểm thử tự động lên 77 bài test bao phủ từ đầu đến cuối.
  >
  > Bây giờ em xin đi lần lượt vào **3 luồng xử lý chính** của bản cập nhật này."

---

### Slide 3 — Luồng 1: Giám sát & Phát hiện Drift Tự Động Cập Nhật *(~1,5 phút)*

- **Hiển thị trên slide:** Sơ đồ 4 bước cực gọn, dễ nhìn (mỗi bước 1 hộp):
  1. **Nhận tin & ghi ẩn danh:** Dự đoán SMS xong → chỉ lưu 5 con số đặc trưng (*độ dài, số từ, tỷ lệ số, tỷ lệ chữ hoa, có link*) — **0% nội dung SMS gốc**.
  2. **Tự động kích hoạt:** Cứ có thêm **50 tin nhắn mới** *(hoặc đều đặn **60 giây/lần**)* → tự so sánh dữ liệu mới với dữ liệu gốc lúc huấn luyện.
  3. **Lọc nhiễu chống báo giả:** Chỉ kết luận khi đủ ít nhất **30 tin**, giãn cách tối thiểu **10 giây**, và tự bỏ qua nếu không có dữ liệu mới.
  4. **Cập nhật & cảnh báo:** Nếu phân phối bất thường → tự động bật cờ **DRIFT** trên **11 biểu đồ Grafana** và phát **cảnh báo Warning** chỉ rõ *lệch đặc trưng* hay *lệch tỷ lệ 3 nhãn*.
- **Lời thoại gợi ý:**
  > "Luồng nâng cấp đầu tiên là **tự động phát hiện trôi dữ liệu — hay còn gọi là Auto-Drift**. Ở `v1`, muốn biết dữ liệu có bất thường không thì kỹ sư phải tự gõ lệnh kiểm tra. Sang `sms_v2`, toàn bộ quy trình này chạy hoàn toàn tự động qua **4 bước đơn giản**:
  >
  > **Bước 1:** Khi tin nhắn gửi vào API, hệ thống dự đoán bình thường rồi chỉ lưu lại 5 con số thống kê ẩn danh như độ dài hay có chứa đường link không — **tuyệt đối không lưu nội dung tin nhắn thật** để đảm bảo quyền riêng tư.
  >
  > **Bước 2:** Thay vì đợi người chạy tay, hệ thống tự theo dõi ngầm: hễ có thêm **50 tin nhắn mới** — hoặc đều đặn **mỗi 60 giây** khi ít khách — nó tự động lấy nhóm tin gần nhất đi so sánh với dữ liệu chuẩn lúc huấn luyện.
  >
  > **Bước 3:** Để không báo động giả, hệ thống có bộ lọc an toàn: phải gom đủ ít nhất **30 tin** mới đánh giá, và nếu không có tin mới đổ vào thì tự nghỉ cho nhẹ máy.
  >
  > **Bước 4:** Khi phát hiện bất thường — ví dụ đột ngột xuất hiện đợt tin lừa đảo `smishing` — hệ thống tự cập nhật báo cáo, lưu lịch sử theo thời gian, đẩy lên **11 biểu đồ Grafana** và tự bật **cảnh báo Warning** chỉ rõ đặc trưng nào đang bị lệch."

---

### Slide 4 — Luồng 2: Xử lý khi có Drift & Cô lập chạy song song `v1` / `v2` *(~1,5 phút)*

- **Hiển thị trên slide:** Chia làm 2 khối rõ ràng theo 2 câu hỏi:
  - **Khối A — Khi thấy cảnh báo Drift, hệ thống làm gì tiếp?**
    - **Bước 1:** Drift **CHỈ cảnh báo**, **KHÔNG tự sửa hay tự train lại mô hình** (tránh dùng nhãn đoán sai làm hỏng model).
    - **Bước 2:** Kỹ sư kiểm tra cảnh báo, thu thập tin nhắn mới **đã gán nhãn đúng** rồi thả vào thư mục đầu vào (`data/incoming/`).
    - **Bước 3:** Hệ thống tự phát hiện dữ liệu mới → huấn luyện lại → đưa qua **cổng kiểm duyệt chất lượng (Promotion Gate)** (chỉ duyệt nếu tốt hơn bản cũ và không chặn nhầm tin thật) → tự **nạp nóng** mô hình mới mà không cần tắt API.
  - **Khối B — Nâng cấp lên `v2` có ảnh hưởng `v1` đang chạy không?**
    - **Cụm `v1`:** giữ nguyên ở cổng `8000 / 19090 / 3000`, dashboard & log riêng.
    - **Cụm `v2`:** tách hẳn sang cổng `8001 / 19091 / 3001`, container riêng, image riêng, dashboard `v2` riêng, file log/drift riêng.
    - ⟶ **Hai bản chạy song song cùng lúc, 0% ảnh hưởng lẫn nhau.**
- **Lời thoại gợi ý:**
  > "Tiếp theo là hai câu hỏi thực tế nhất khi vận hành bản cập nhật này.
  >
  > **Câu hỏi thứ nhất:** *Khi Grafana báo Warning Drift thì hệ thống có tự huấn luyện lại mô hình luôn không?* Câu trả lời là **KHÔNG**. Vì tin nhắn thực tế đi qua API chưa có đáp án đúng — nếu tự lấy kết quả dự đoán để học lại sẽ làm mô hình ngày càng sai lệch. Vì vậy, luồng xử lý của `sms_v2` là: Drift chỉ báo cho kỹ sư biết; khi kỹ sư bổ sung dữ liệu **đã gán nhãn đúng** vào thư mục đầu vào, hệ thống mới tự huấn luyện lại, chấm điểm qua cổng kiểm duyệt Promotion Gate, và chỉ khi bản mới thực sự tốt hơn mới tự nạp nóng thay thế bản cũ mà không gây gián đoạn dịch vụ.
  >
  > **Câu hỏi thứ hai:** *Bật bản `v2` lên có làm hỏng hay đè lên bản `v1` đang chạy không?* Nhóm đã tách riêng hoàn toàn `v1` và `v2` như hai hệ thống độc lập — khác cổng truy cập, khác tên container, khác thư mục dashboard và khác cả file log. Nhờ đó ta có thể bật song song cả `v1` và `v2` trên cùng một máy để kiểm chứng trực tiếp trước khi chuyển đổi."

---

### Slide 5 — Luồng 3: Đóng gói & Triển khai Offline qua LAN (Không cần Internet) *(~1,5 phút)*

- **Hiển thị trên slide:**
  - **Bối cảnh:** Máy A (có Internet) cần đưa trọn bộ dịch vụ sang Máy B (**không có Internet**, chỉ nối chung mạng LAN).
  - **Tại sao Máy A phải phát hành 3 Docker image + 1 gói Model riêng?**
    - **3 Docker image** (phát qua kho nội bộ LAN cổng `1111`): vì Máy B không lên Internet tải được nên Máy A chuẩn bị sẵn cả 3 dịch vụ: **(1) API dự đoán**, **(2) Prometheus** *(đo số liệu)*, **(3) Grafana** *(xem biểu đồ)* — hỗ trợ cả chip Intel/AMD và ARM.
    - **1 gói Model ZIP tách riêng** (phát qua máy chủ tệp LAN cổng `2222`): chứa file mô hình + mã kiểm tra **SHA-256** → sau này đổi mô hình mới chỉ cần gửi lại mỗi file ZIP nhỏ vài trăm KB, **không phải gửi lại 3 Docker image nặng**.
  - **Luồng 3 bước triển khai:**
    1. **Máy A phát hành:** Đẩy 3 Docker image lên kho LAN (`:1111`) và mở máy chủ tệp (`:2222`) phát gói model + bộ cài.
    2. **Máy B tự cài & kiểm chứng:** Tải bộ cài → kéo 3 image từ Máy A → **kiểm tra mã SHA-256 và dung lượng file model** (sai là dừng ngay, giữ nguyên model cũ) → tự khởi chạy hệ thống.
    3. **Vận hành thuần Offline:** Cài xong có thể **rút hẳn mạng LAN lẫn Internet**. Bản Offline **tắt Auto-Drift và tắt ghi log**, chỉ làm đúng 1 việc là **dự đoán nhanh và ổn định**.
- **Lời thoại gợi ý:**
  > "Luồng nâng cấp thứ ba trong `sms_v2` giải quyết bài toán triển khai cho **máy chủ nội bộ không có Internet**.
  >
  > Hãy hình dung chúng ta có **Máy A** có Internet dùng để xây dựng và huấn luyện, cần chuyển toàn bộ sang **Máy B** không có Internet nằm trong cùng mạng LAN.
  >
  > Ở đây Máy A tách rõ **2 thứ để chuyển sang Máy B**: thứ nhất là **3 Docker image** gồm **API dự đoán, Prometheus và Grafana** đẩy lên kho chứa nội bộ trong mạng LAN — lý do phải có đủ 3 image là vì Máy B không có Internet nên không thể tự tải Prometheus hay Grafana từ Docker Hub được. Thứ hai là **file mô hình được đóng gói ZIP riêng** kèm mã kiểm tra SHA-256; cách tách này rất lợi vì sau này khi có mô hình mới, ta chỉ cần chép mỗi file ZIP vài trăm kilobyte sang rồi nạp nóng, không cần gửi lại 3 Docker image nặng.
  >
  > Trên **Máy B**, người vận hành chỉ cần chạy một lệnh cài đặt: máy tự kéo 3 image qua mạng LAN, tự kiểm tra mã SHA-256 để chắc chắn file mô hình không bị lỗi hay bị chỉnh sửa — nếu sai thì dừng ngay và giữ nguyên bản cũ — rồi tự khởi động dịch vụ. Sau khi cài xong, kể cả **rút hẳn dây mạng LAN lẫn Internet**, Máy B vẫn chạy ổn định. Và đúng như thiết kế tách vai trò, bản Offline **tắt hẳn Auto-Drift và tắt ghi log** để tập trung duy nhất vào nhiệm vụ dự đoán."

---

### Slide 6 — Kết quả kiểm chứng thực tế *(~1 phút)*

- **Hiển thị trên slide:** 4 con số kiểm chứng thật (đều đã chạy quan sát trực tiếp):
  1. **77 / 77 bài kiểm thử tự động A→Z PASS** (~2,8 giây) — từ làm sạch, huấn luyện, Promotion Gate, Auto-Drift, bảo mật ZIP/SHA-256 đến kiểm tra cấu hình Docker & bộ demo 30 mẫu mới.
  2. **6 container chạy song song thành công** (3 container `v1` + 3 container `v2` trên cùng máy, 0 xung đột).
  3. **Kiểm chứng sống Auto-Drift trên container `v2`:** Gửi đợt 55 tin lừa đảo → tự động chuyển trạng thái **DRIFT (`1`)** không cần gõ lệnh; sau đó gửi 575 tin thực tế bình thường → tự động hồi phục về **OK (`0`)**, trong khi `v1` bên cạnh hoàn toàn không bị tác động.
  4. **CI/CD 2 bước mở rộng:** Kiểm tra cả 2 cấu hình Compose (`v2` & `offline`) và smoke test sống đủ **9 API endpoints**.
- **Lời thoại gợi ý:**
  > "Mọi nâng cấp trên đều đã được nhóm kiểm chứng thực tế chứ không chỉ dừng ở thiết kế. Bộ kiểm thử tự động đã tăng từ 50 lên **77 bài test từ A đến Z** và pass 100% trong chưa đầy 3 giây.
  >
  > Ở mức vận hành thực tế, nhóm đã dựng song song toàn bộ **6 container** của `v1` và `v2` cùng lúc. Khi bắn thử một đợt tin nhắn lừa đảo vào `v2`, hệ thống lập tức tự chuyển trạng thái cảnh báo Drift lên 1 trên Prometheus và Grafana; và khi đổ lại gần 600 tin nhắn thực tế bình thường, hệ thống tự động hồi phục về 0 — toàn bộ diễn ra tự động không cần gõ một lệnh nào, còn cụm `v1` vẫn giữ nguyên trạng thái ban đầu."

---

### Slide 7 — Đánh giá khách quan: Điểm Mạnh & Điểm Yếu của `sms_v2` *(~1,5 phút)*

- **Hiển thị trên slide:** Bảng 2 cột đối xứng, súc tích:

| Điểm Mạnh nổi bật | Điểm Yếu & Hạn chế thực tế |
|---|---|
| 1. **Tự động hóa khâu giám sát & cảnh báo sớm** mà vẫn đảm bảo **0% dữ liệu tin nhắn gốc** bị lộ ra log/báo cáo. | 1. **Bước cài Offline lần đầu vẫn cần mạng LAN** để kéo Docker image từ Máy A; nếu cô lập hoàn toàn chỉ dùng USB thì cần bổ sung xuất/nhập file ảnh `.tar`. |
| 2. **An toàn vận hành nhiều lớp:** Drift không tự train mù; cập nhật model qua Promotion Gate; chuyển giao model kiểm SHA-256 & ghi nguyên tử; vá lỗi trùng cổng Windows (`9090` → `19090`) và lỗi xuống dòng WSL2. | 2. **Kênh truyền LAN hiện ở mức môi trường nội bộ tin cậy:** Registry (`:1111`) và File Server (`:2222`) dùng HTTP chưa có mã hóa TLS và tài khoản đăng nhập. |
| 3. **Nâng cấp không gián đoạn:** Tách biệt hoàn toàn `v1`, `v2` và `offline`, có thể chạy song song để kiểm chứng trước khi chuyển đổi. | 3. **Chưa kiểm thử trên 2 máy LAN vật lý riêng biệt** (mới kiểm thử đầy đủ cục bộ, đa container và mô phỏng E2E). |
| 4. **Gọn nhẹ thuần CPU, kiểm chứng A→Z:** Chạy được ngay trên máy cá nhân với 77 bài test tự động bảo vệ hồi quy. | 4. **Online và Offline hiện chạy độc lập**, chưa có lớp định tuyến tự động chuyển từ Online sang Offline khi mạng đứt giữa chừng. |

- **Lời thoại gợi ý:**
  > "Nhìn một cách khách quan, `sms_v2` có 4 điểm mạnh rõ rệt: giám sát Drift hoàn toàn tự động nhưng vẫn bảo mật tuyệt đối quyền riêng tư người dùng; cơ chế bảo vệ vận hành chặt chẽ từ Promotion Gate đến xác thực SHA-256; khả năng chạy song song không làm ảnh hưởng phiên bản cũ; và bộ 77 bài test tự động gọn nhẹ chạy thuần CPU.
  >
  > Tuy nhiên, nhóm cũng thẳng thắn nhìn nhận 4 điểm yếu còn tồn tại: thứ nhất, luồng Offline hiện tại vẫn cần mạng LAN ở bước cài lần đầu chứ chưa đóng gói sẵn file image cho USB cô lập 100%; thứ hai, hai cổng truyền LAN đang dùng HTTP thuần nên chỉ phù hợp mạng nội bộ tin cậy, cần bật TLS và mật khẩu nếu đưa ra môi trường sản xuất lớn; thứ ba, luồng hai máy LAN mới kiểm chứng cú pháp, cấu hình và E2E cục bộ chứ chưa test trên hai máy vật lý thật; và thứ tư, hai chế độ Online và Offline hiện chưa tự chuyển mạch cho nhau khi mạng bị gián đoạn giữa chừng."

---

### Slide 8 — Hướng mở rộng tiếp theo & Kết bài *(~1 phút)*

- **Hiển thị trên slide:** Sơ đồ nhỏ **Online-First Failover**:
  `Client` → `Bộ định tuyến thông minh (Timeout + Circuit Breaker)` → Ưu tiên gọi **Online `sms_v2`** → Nếu mất mạng / timeout / lỗi 5xx tự chuyển tức thì sang **Offline cục bộ** (~4 ms) → Khi có mạng lại tự thăm dò hồi phục về Online.
- **Lời thoại gợi ý:**
  > "Để giải quyết nốt điểm yếu cuối cùng, nhóm đã hoàn thiện tài liệu thiết kế cho giai đoạn tiếp theo — **cơ chế ưu tiên Online, tự động chuyển sang Offline khi mất mạng**. Thay vì chỉ dựa vào mỗi request timeout, thiết kế phân tích đủ 10 tình huống thực tế như mất kết nối tức thì, lỗi server 5xx, không chuyển nhầm khi dữ liệu đầu vào sai 422, và dùng **Circuit Breaker** để tránh bị chậm dây chuyền khi mạng đứt lâu.
  >
  > Tóm lại, `sms_v2` đã đưa dự án từ một pipeline huấn luyện–phục vụ tốt sang một hệ thống **giám sát chủ động, nâng cấp an toàn không gián đoạn và sẵn sàng triển khai cả Online lẫn Offline**. Em xin cảm ơn thầy và các bạn đã lắng nghe, rất mong nhận được câu hỏi và góp ý ạ!"

---

## Phụ Lục A — Danh Sách Ảnh Chụp Chứng Minh Chạy Thực Tế Cần Đưa Vào Slide

Để bài thuyết trình thuyết phục (có bằng chứng chạy thật thay vì chỉ nói lý thuyết), bạn nên chuẩn bị **7 ảnh chụp màn hình cốt lõi** theo đúng thứ tự slide dưới đây:

| # | Ảnh cần chụp | Mở ở đâu / Chạy gì để chụp | Chứng minh điều gì cho người xem? | Dùng cho Slide |
|---|---|---|---|---|
| **Ảnh 1** | **6 container `v1` & `v2` chạy song song** | Docker Desktop (tab *Containers*) hoặc lệnh `docker ps` | Chứng minh cụm `v1` (`:8000 / :19090 / :3000`) và cụm `v2` (`:8001 / :19091 / :3001`) chạy đồng thời, hoàn toàn cô lập, không xung đột. | Slide 4, Slide 6 |
| **Ảnh 2** | **Swagger UI `v2` đủ 9 endpoints & thử 1 tin SMS** | Mở `http://localhost:8001/docs` (chụp danh sách 9 API, nổi bật 2 API mới `POST /drift/check` & `GET /drift/history`) + 1 kết quả `POST /predict` | Chứng minh API `v2` hoạt động thật, giữ tương thích ngược và bổ sung API quản trị Drift. | Slide 2, Slide 3 |
| **Ảnh 3** | **Auto-Drift tự phát hiện `0 → 1` & tự hồi phục `1 → 0`** | Gọi `GET http://localhost:8001/drift/history` (hoặc `GET /drift`) + `GET /metrics` đoạn `sms_drift_*` | Chứng minh **không cần chạy lệnh tay**, hệ thống tự kích hoạt (`trigger: "request_count"`), tự bật `drift_detected: true` khi có Smishing Surge và tự về `false` khi lưu lượng bình thường trở lại. | Slide 3, Slide 6 |
| **Ảnh 4** | **So sánh Grafana `v1` (5 panel) vs Grafana `v2` (11 panel + Alert Warning)** | Đặt 2 ảnh cạnh nhau: `http://localhost:3000` (`v1`) và `http://localhost:3001` (`v2`, kèm ảnh tab *Alerting* có rule `SMS v2 Data or Label Drift Detected`) | Chứng minh trực quan nhất mức độ nâng cấp quan sát của `v2` (biểu đồ p-value từng đặc trưng, Drift Share %, đường chuyển `1 → 0`, cảnh báo Warning) trong khi `v1` vẫn giữ nguyên vẹn. | Slide 3, Slide 4, Slide 6 |
| **Ảnh 5** | **Prometheus `v2` đang thu thập số liệu `UP`** | Mở `http://localhost:19091/targets` | Chứng minh luồng thu thập số liệu `api_v2 → Prometheus v2` kết nối thông suốt (`State: UP`). | Slide 6 *(hoặc phụ lục)* |
| **Ảnh 6** | **Đóng gói & kiểm tra bảo mật mô hình Offline (`model_transfer`)** | Terminal chạy lệnh `export` ra `sms-model.zip`, `install` kèm `--expected-sha256` thành công, và kết quả `pytest tests/test_model_transfer.py -v` (`15 passed`) | Chứng minh luồng đóng gói/xác thực SHA-256 chạy thật, **chặn được file giả mạo SHA-256 & Zip Bomb** mà không làm hỏng mô hình cũ. *(Nếu có thêm ảnh chạy `docker-compose.offline.yml` trả `GET /drift` = `no_report` càng tốt.)* | Slide 5 |
| **Ảnh 7** | **Toàn bộ 77 bài kiểm thử A→Z & chất lượng mã ALL PASS** | Terminal chạy `pytest -q` (`77 passed`), `ruff check .` (`All checks passed!`), `pre-commit run --all-files` (`6/6 Passed`) *(và ảnh GitHub Actions CI xanh nếu đã push)* | Chứng minh hệ thống đã được kiểm thử tự động từ A đến Z, không làm vỡ tính năng cũ khi gộp bản `v2` và bản Offline. | Slide 6 |

---

## Phụ Lục B — Gợi Ý Demo Sống Nhanh (2 Phút, Không Đụng Code)

1. **Chứng minh `v1` và `v2` chạy song song độc lập (20 giây):**
   - Mở Docker Desktop (hoặc `docker ps`) chỉ 6 container: 3 container `v1` (`:8000/:19090/:3000`) và 3 container `v2` (`:8001/:19091/:3001`).
2. **Xem Dashboard `v1` vs `v2` (40 giây):**
   - Mở `http://localhost:3000` (Grafana `v1`, 5 panel gốc nguyên vẹn).
   - Mở `http://localhost:3001` (Grafana `v2`, 11 panel + Alert rule Warning).
3. **Demo Auto-Drift tự cập nhật (60 giây):**
   - Mở Swagger UI `http://localhost:8001/docs` → gọi thử `GET /drift` và `GET /drift/history` cho thấy lịch sử tự ghi nhận quá trình `DRIFT (1) → OK (0)` mà không cần gõ lệnh CLI.
   - *(Tùy chọn)* Gửi 1 batch tin nhắn lừa đảo vào `/predict/batch` rồi refresh `/drift` và Grafana `:3001` để thấy cờ Drift tự bật lên `1`.

---

## Phụ Lục C — 6 Câu Hỏi Phản Biện Thường Gặp (Q&A) & Gợi Ý Trả Lời

1. **Hỏi:** *Tại sao khi hệ thống phát hiện Drift lại không tự động huấn luyện lại mô hình luôn cho tiện?*
   **Đáp:** Vì các tin nhắn đi qua API chưa có nhãn đúng (ground truth). Nếu tự lấy kết quả dự đoán của chính mô hình để train lại sẽ tạo vòng lặp sai lệch (*confirmation bias / model collapse*). Do đó nhóm chỉ cho Drift phát cảnh báo sớm (Warning), còn việc train lại chỉ kích hoạt khi có dữ liệu đã được gán nhãn thật đưa vào `data/incoming/` và phải vượt qua cổng kiểm duyệt Promotion Gate.

2. **Hỏi:** *Tại sao bản Offline lại tắt Auto-Drift?*
   **Đáp:** Vì bản Offline được thiết kế chỉ làm nhiệm vụ dự đoán trên máy không có Internet và không mang theo tập dữ liệu tham chiếu lúc huấn luyện. Tắt Auto-Drift và tắt ghi log giúp máy Offline nhẹ, phản hồi nhanh, không bị phình ổ đĩa theo thời gian và không sinh cảnh báo lỗi giả do thiếu file tham chiếu.

3. **Hỏi:** *Nếu máy triển khai Offline không có cả mạng LAN lẫn Internet (chỉ có USB) thì có dùng được không?*
   **Đáp:** Phần đóng gói mô hình (`sms-model.zip` + kiểm tra SHA-256) dùng được ngay qua USB. Riêng 3 Docker image trong luồng hiện tại đang truyền qua Registry nội bộ trên LAN để tiện đa kiến trúc `amd64`/`arm64`; nếu môi trường cô lập 100% chỉ dùng USB thì chỉ cần bổ sung thêm 1 bước lưu/nạp ảnh Docker (`.tar`) là chạy hoàn toàn không cần mạng.

4. **Hỏi:** *Làm sao nhóm chắc chắn bản `v2` không làm hỏng hay đè lên bản `v1` đang chạy?*
   **Đáp:** Nhóm tách biệt toàn bộ 5 lớp: tên project Compose riêng, tên container riêng, tag image riêng (`v2`), dải cổng host riêng (`8001/19091/3001` — đồng thời né dải cổng `9081–9180` hay bị Windows khóa), và tách hẳn thư mục cấu hình `monitoring_v2/` cùng file log/drift `*_v2`. Thực tế 6 container của cả 2 bản đã chạy song song ổn định.

5. **Hỏi:** *Truyền mô hình qua LAN HTTP như vậy có an toàn không?*
   **Đáp:** Nhóm đã nhận diện rõ giới hạn này ở phần điểm yếu: bản mẫu dùng HTTP nên chỉ phù hợp mạng LAN tin cậy (phòng lab/nội bộ). Tuy nhiên nhóm đã gia cố sẵn 3 lớp: mã băm SHA-256 ngoài băng để người vận hành đối chiếu chống giả mạo, cơ chế chặn Zip Bomb khi giải nén, và ghi thay thế nguyên tử để file hỏng không làm sập mô hình cũ. Khi đưa lên sản xuất thật sẽ bổ sung TLS và tài khoản cho Registry.

6. **Hỏi:** *Hệ thống xử lý quyền riêng tư tin nhắn người dùng như thế nào khi theo dõi Drift?*
   **Đáp:** Hệ thống áp dụng nguyên tắc *Privacy-by-Design*: tuyệt đối **0% nội dung SMS gốc** được lưu vào log, file tham chiếu, báo cáo drift hay lịch sử drift — chỉ lưu 5 chỉ số thống kê ẩn danh (độ dài, số từ, tỷ lệ số, tỷ lệ chữ hoa, có link hay không) và có bài test tự động khẳng định không rò rỉ chuỗi bí mật ra đĩa.
