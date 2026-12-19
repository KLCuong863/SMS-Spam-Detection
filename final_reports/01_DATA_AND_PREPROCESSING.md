# Chuyên đề 1: Dữ liệu Đa nguồn, Data Card & Tiền xử lý 2 tầng

> Tài liệu mô tả chi tiết tầng dữ liệu của hệ thống `SMS-Spam-Detection v0.2.0`: nguồn dữ liệu, kiểm toán chất lượng, cơ chế tự động nạp dữ liệu mới, kiến trúc tiền xử lý 2 tầng (`src/spam_detection/data.py`, `src/spam_detection/preprocess.py`), chiến lược chia 3 tập và quản lý rủi ro dữ liệu. Mọi số liệu được đối chiếu trực tiếp từ `reports/cleaning_report.json`.

---

## 1. Nguồn Dữ liệu & Kiểm tra Toàn vẹn (SHA-256)

Hệ thống hợp nhất **3 nguồn dữ liệu** khai báo tường minh trong `conf/config.yaml` (`data.sources`):

| Nguồn | File cục bộ | Quy mô thô | Nhãn cung cấp | Cơ chế tải & Kiểm tra toàn vẹn |
|---|---|---:|---|---|
| **1. UCI SMS Spam Collection** | `data/raw/SMSSpamCollection` | 5.574 | `ham` (4.827), `spam` (747) | Tự động tải `.zip` từ UCI Archive (Almeida et al., 2011), SHA-256 `7d039a24a608...` |
| **2. Mendeley Balanced Spam & Smishing** *(DOI `10.17632/vmg875v4xs.1`, CC BY 4.0)* | `data/raw/Dataset_10191.csv` | 10.191 | `ham` (3.397), `spam` (3.397), `smishing` (3.397) | Tải trực tiếp zero-auth từ Mendeley Data, **xác thực SHA-256 chính thức** `68f464b4276d6c7e6967fccadb48e443cf3330dd529bd750ff237db98c33d08e` |
| **3. Auto-Ingest Drop-in** | `data/incoming/*.{csv,tsv,jsonl}` | Mở rộng động | `ham`, `spam`, `smishing` | Tự động quét và nạp mọi file có 2 cột `label`, `text` (không phân biệt hoa/thường), tự tính SHA-256 riêng cho từng file |

- **Fingerprint tổng hợp (`data_manifest.fingerprint_sha256`):** `097f0b3bf817088f...` — bất kỳ file mới nào được thả vào `data/incoming/` hoặc thay đổi byte ở dữ liệu nguồn đều làm thay đổi fingerprint và được lưu vào `reports/cleaning_report.json`, `reports/metrics.json` và metadata của `models/model.joblib` (hiển thị tại `GET /model`).
- **Lý do chọn Mendeley thay vì NUS SMS Corpus:** Kiểm toán thực tế cho thấy NUS SMS Corpus (55.835 tin) chứa **100% `ham`** (0 spam, kéo tỷ lệ spam tụt xuống ~1,2% gây lệch 80:1) và link JSON trỏ sang Kaggle yêu cầu xác thực. Ngược lại, Mendeley tải trực tiếp zero-auth, có SHA-256 chính thức, mở rộng bài toán lên **3 lớp thực tế (`ham / spam / smishing`)** và bổ sung **+3.628 tin đe dọa duy nhất mới** ngoài bộ UCI.

---

## 2. Kết quả Kiểm toán & Phân tích Khám phá (EDA)

### 2.1 Phát hiện kiểm toán trên dữ liệu thô trước làm sạch
- Bộ UCI (5.574 dòng) chứa **403 dòng trùng (7,23%)**, 309 dòng có HTML entities (`&lt;#&gt;`, `&amp;`), 483 dòng non-ASCII (`£`).
- Bộ Mendeley (10.191 dòng) có **22,18% trùng lặp nội bộ** (riêng `spam` trùng **42,2%**, `smishing` trùng **22,8%**) và **47,05% trùng nguyên văn với UCI** (do nguồn gốc Mishra & Soni 2022 kế thừa từ UCI), cùng 35–47 cặp xung đột nhãn giữa `spam` và `smishing` (nhưng **0 xung đột với `ham`**).
- Một phần mẫu tăng cường lớp `spam`/`smishing` của Mendeley mang dạng thay từ đồng nghĩa (ví dụ *"waitress to be collected"* thay vì *"waiting"*), được ghi nhận công khai trong mục rủi ro.

### 2.2 Thống kê đặc trưng trên 9.095 tin sạch duy nhất

| Lớp | Số lượng | Tỷ lệ | Độ dài TB (ký tự) | Trung vị (ký tự) | Tỷ lệ chữ số | Chứa URL | **Chứa SĐT/đầu số** | Từ khóa quảng cáo/khẩn cấp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ham`** | 4.888 | 53,74% | 70,9 | 53 | 0,45% | 0,04% | **0,16%** | 2,09% |
| **`spam`** | 1.876 | 20,63% | 141,9 | 147 | 9,01% | 13,38% | **69,99%** | 45,68% |
| **`smishing`** | 2.331 | 25,63% | 146,9 | 150 | 11,76% | 14,63% | **87,34%** | 57,79% |

![Phân bố 3 lớp và phân tách đặc trưng sau làm sạch](figures/01_class_and_feature_distribution.png)

*Hình 1.1: Phân bố 3 lớp sau làm sạch (A), phân bố độ dài ký tự (B) và mức phân tách đặc trưng (C). Sự khác biệt đột biến của `has_phone` (**87,3%** ở `smishing` vs **0,16%** ở `ham`) và `has_url` là căn cứ kỹ thuật trực tiếp để thiết kế lớp chuẩn hóa thực thể ở Tầng 2.*

---

## 3. Kiến trúc Tiền xử lý 2 tầng (`src/spam_detection/preprocess.py`)

### 3.1 Tầng 1 — Làm sạch cấp Dataset (Offline, trước khi `split`)
Hàm `clean_dataset()` thực hiện 4 bước tuần tự và xuất bằng chứng định lượng ra `reports/cleaning_report.json`:
1. **Chuẩn hóa schema & nhãn:** ép nhãn chữ thường, loại bỏ mọi dòng ngoài `{"ham", "spam", "smishing"}` (`n_invalid_labels_dropped = 0`).
2. **Làm sạch chuỗi gốc (`normalize_raw_text`):** `html.unescape()` (`&lt;#&gt;` → `<#>`, `&amp;` → `&`), `unicodedata.normalize("NFKC")`, gom khoảng trắng về 1 space, loại chuỗi `< 2` ký tự (`n_short_or_empty_dropped = 0`).
3. **Khử trùng lặp theo `text.lower()`:** loại bỏ **6.438 dòng trùng nguyên văn**.
4. **Giải quyết xung đột nhãn thông minh (`conflict_strategy = "prefer_more_specific"`):**
   - Nếu cùng một câu xuất hiện ở nguồn 2 lớp thô `uci` với nhãn `spam` và ở nguồn 3 lớp chi tiết `mendeley` (hoặc `incoming:*`) với nhãn `smishing` → giữ nhãn chi tiết **`smishing`** (**196 dòng được tinh chỉnh**).
   - Mọi xung đột nhãn thực sự khác (nội bộ cùng nguồn hoặc đụng `ham`) → **loại bỏ hoàn toàn** (**232 dòng xung đột bị loại**).

### 3.2 Tầng 2 — Chuẩn hóa văn bản theo thực thể (`TextPreprocessor` trong `sklearn.Pipeline`)
Class `TextPreprocessor(BaseEstimator, TransformerMixin)` được nhúng làm **bước 1** bên trong `Pipeline([("prep", TextPreprocessor), ("tfidf", TfidfVectorizer), ("clf", clf)])`:

| Cờ cấu hình (`conf/config.yaml:preprocess`) | Mẫu nhận diện | Token chuẩn thay thế | Ý nghĩa ML |
|---|---|---|---|
| `unescape_html`, `normalize_unicode` | HTML entities, ký tự full-width/accent | Chuỗi NFKC sạch | Xử lý tin nhắn thô gửi từ API giống hệt lúc train |
| `replace_url` | `http(s)://...`, `www....`, `bit.ly/...` | `__URL__` | Gom mọi đường link lạ về 1 tín hiệu chung, tránh OOV |
| `replace_email` | `user@domain.tld` | `__EMAIL__` | Nhận diện tin giả mạo yêu cầu gửi email xác minh |
| `replace_placeholders` | `<#>`, `<DECIMAL>`, `<TIME>`, `<URL>` | `__PLACEHOLDER__` | Bảo toàn token ẩn danh của tập SMS |
| `replace_money` | `£500`, `$1000`, `10p/min`, `200 pounds` | `__MONEY__` | Khai thác tín hiệu trúng thưởng/tiền tệ |
| `replace_phone` | SĐT quốc tế/UK/IN, đầu số SMS 5–6 chữ số | `__PHONE__` | Tách mạnh `smishing` (87,3%) và `spam` (70,0%) khỏi `ham` (0,16%) |
| `replace_numbers` | Các số rời rạc còn lại | `__NUM__` | Giảm phân mảnh từ vựng TF-IDF |

> **Lợi ích MLOps cốt lõi:** Vì `TextPreprocessor` được đóng gói bên trong `models/model.joblib`, FastAPI serving **tự động thực thi 100% cùng bộ tiền xử lý như lúc train**, triệt tiêu hoàn toàn *training–serving skew*.

---

## 4. Chiến lược Chia 3 tập & Chống Rò rỉ Dữ liệu (`70 / 15 / 15`)

Thực thi bởi `split_train_val_test(cleaned_df, val_size=0.15, test_size=0.15, seed=42)` **sau khi đã khử trùng 100%**:

| Tập dữ liệu | File xuất (`data/processed/`) | Tổng mẫu | `ham` | `spam` | `smishing` | Mục đích sử dụng |
|---|---|---:|---:|---:|---:|---|
| **Train (70%)** | `train.csv` | **6.366** | 3.421 | 1.313 | 1.632 | Fit `Pipeline`, xuất `reports/reference_features.csv` cho Drift |
| **Val (15%)** | `val.csv` | **1.364** | 733 | 282 | 349 | **Chọn ngưỡng đe dọa tối ưu độc lập** (`0.60`), không chạm `test` |
| **Test (15%)** | `test.csv` | **1.365** | 734 | 281 | 350 | Đánh giá cuối cùng & cổng thẩm định Promotion Gate |

- **Kiểm chứng chống rò rỉ:** kiểm tra giao tập hợp chuỗi thường (`train ∩ val`, `train ∩ test`, `val ∩ test`) cho kết quả **`0 / 0 / 0` (0% overlap)**.

![Phễu làm sạch đa nguồn và chia 3 tập 70/15/15](figures/02_data_split_and_duplicates.png)

*Hình 1.2: (A) Phễu làm sạch từ 15.765 dòng thô xuống 9.095 tin duy nhất; (B) Chia 3 tập Stratified 70/15/15 bảo toàn phân bố 3 lớp.*

---

## 5. Data Card Chuẩn & Quản lý Rủi ro Dữ liệu

| Hạng mục Data Card | Nội dung xác thực (`v0.2.0`) |
|---|---|
| **Nguồn & Giấy phép** | UCI SMS Spam Collection (học thuật công khai) + Mendeley `vmg875v4xs/1` (**CC BY 4.0**) |
| **Ngôn ngữ & Phạm vi** | Tiếng Anh (UK/US/Singapore/Ấn Độ); hỗ trợ mở rộng thêm nguồn mới qua `data/incoming/` |
| **Độ toàn vẹn** | Xác thực tự động SHA-256 cho Mendeley + ghi fingerprint tổng hợp vào mọi artifact |
| **Quyền riêng tư (PII)** | Không commit `data/raw/` hay `data/processed/`; trong vận hành chỉ lưu 5 đặc trưng số ẩn danh (0% raw SMS) |
| **Rủi ro đã nhận diện** | (1) Một số mẫu tăng cường Mendeley mang dạng thay từ đồng nghĩa (near-duplicate) có thể làm chỉ số trên test lạc quan nhẹ; (2) Chưa có dữ liệu SMS tiếng Việt/lừa đảo ngân hàng nội địa → giải pháp là bổ sung tập dữ liệu mới vào `data/incoming/` và retrain qua Promotion Gate |
| **Cách tái lập** | `python -m spam_detection.data && python -m spam_detection.preprocess` (hoặc `dvc repro`) |
