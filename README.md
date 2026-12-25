# SMS Spam & Smishing Detection — MLOps Pipeline

> Dự án môn **IT5414 – Vận hành hệ thống học máy** · Repository: [KLCuong863/SMS-Spam-Detection](https://github.com/KLCuong863/SMS-Spam-Detection)
> Phân loại tự động tin nhắn SMS tiếng Anh thành **3 lớp** (`ham` / `spam` / `smishing`), được xây dựng và vận hành như một hệ thống học máy hoàn chỉnh chạy thuần CPU: dữ liệu đa nguồn → tiền xử lý 2 tầng → huấn luyện & chọn ngưỡng → Promotion Gate → triển khai API nạp nóng → giám sát & phát hiện drift ẩn danh.

---

## 1. Mục tiêu tổng thể

Tin nhắn rác (`spam`) và tin nhắn lừa đảo giả mạo (`smishing`) gây thiệt hại lớn cho người dùng di động, trong khi việc chặn nhầm tin nhắn hợp lệ (`ham` như mã OTP hay thông báo ngân hàng) làm gián đoạn trải nghiệm nghiêm trọng. Nếu hệ thống phân loại tự động vừa phân tách chính xác `ham` / `spam` / `smishing`, vừa giữ tỷ lệ bảo vệ tin thật cao (`Ham Specificity >= 99%`) và vận hành ổn định khi phân phối tin nhắn thay đổi theo thời gian, đội ngũ kỹ thuật có thể kiểm soát rủi ro bền vững.

Dự án xây dựng một **hệ thống phát hiện SMS Spam & Smishing 3 lớp** (nhãn `ham`, `spam`, `smishing`), với trọng tâm là **vận hành vòng đời mô hình lặp lại được và kiểm chứng được trên CPU** thay vì chỉ tối ưu điểm số cục bộ.

Dự án được coi là thành công khi đạt được:

- **Tái lập (reproducible):** toàn bộ quá trình tải dữ liệu đa nguồn (kiểm tra SHA-256), làm sạch, chia 3 tập `train/val/test`, huấn luyện và đánh giá được tái tạo trên bất kỳ máy nào bằng vài lệnh (`data` → `preprocess` → `train` hoặc `dvc repro`) với kết quả nhất quán.
- **Tự động hóa:** mọi thay đổi đi qua Pull Request; `pre-commit` kiểm tra cục bộ và GitHub Actions CI tự chạy lint, `77` bài kiểm thử `pytest` A→Z, huấn luyện, in bảng kết quả lên Job Summary, build Docker image từ đúng artifact đã train và smoke test `9` endpoint API.
- **Triển khai:** mô hình được phục vụ qua REST API (FastAPI) hỗ trợ Online (`/predict`), Batch (`/predict/batch`) và nạp nóng không cần khởi động lại container (`POST /reload`), đóng gói Docker và khởi chạy trọn bộ bằng `docker compose` trên máy local.
- **Giám sát:** hệ thống ghi log hoàn toàn ẩn danh (**0% nội dung SMS gốc**), phát hiện được data drift (`KS 2 mẫu` trên 5 đặc trưng số) và label shift 3 lớp (`Chi-square`), đồng thời xuất system/model metrics lên dashboard Grafana qua Prometheus.
- **Cập nhật khép kín có cổng kiểm soát:** khi thả dữ liệu mới vào `data/incoming/`, pipeline tự nạp, khử trùng, huấn luyện lại và đưa qua **Promotion Gate đa tiêu chí** (`macro_f1 >= prod` **và** `ham_specificity >= 0.95`) trước khi ghi nguyên tử (`os.replace`) lên production và gọi `POST /reload`.

---

## 2. Framework và cách tích hợp

**Framework bên thứ ba chính: [scikit-learn](https://scikit-learn.org/).** Toàn bộ chuỗi tiền xử lý văn bản, trích xuất đặc trưng và mô hình phân loại 3 lớp được tích hợp thống nhất trong hệ sinh thái `scikit-learn`. Cách tích hợp vào dự án:

1. **Một pipeline duy nhất cho train và serve:** bộ chuẩn hóa thực thể tùy biến `TextPreprocessor` (`__URL__`, `__EMAIL__`, `__PHONE__`, `__MONEY__`, `__NUM__`, `__PLACEHOLDER__`), `TfidfVectorizer` và bộ phân loại (`LogisticRegression` / `MultinomialNB`) được đóng gói chung trong một `sklearn.Pipeline` và lưu ra `models/model.joblib` (`461,4 KB`). FastAPI nhận chuỗi SMS thô và chạy đúng pipeline đó, triệt tiêu hoàn toàn lệch tiền xử lý (*training–serving skew*).
2. **Cấu hình tập trung bằng Hydra:** nguồn dữ liệu, cờ tiền xử lý, siêu tham số TF-IDF/mô hình, danh sách ngưỡng quét, điều kiện Promotion Gate và tham số Drift đều nằm trong [conf/config.yaml](conf/config.yaml), không hard-code trong mã nguồn. Đổi mô hình hoặc siêu tham số chỉ cần ghi đè qua CLI (vd. `python -m spam_detection.train models.logreg.C=1.0`).
3. **Theo dõi thí nghiệm & Model Registry nguyên tử:** mỗi lần chạy tự động lưu snapshot Hydra (`outputs/`), `reports/metrics.json`, `reports/metrics_history.csv`, `reports/confusion_matrix_*.csv`, tự sinh [reports/evaluation_report.md](reports/evaluation_report.md) và hỗ trợ log tùy chọn lên Weights & Biases (`wandb`). Quản trị phiên bản dùng file-based Registry nguyên tử (`tempfile` + `os.replace`) lưu `models/registry/production.json`, lịch sử dòng dõi `history.jsonl`, bằng chứng kiểm duyệt `reports/promotions/<run_id>.json` và hỗ trợ rollback qua CLI.
4. **Phục vụ nhẹ & Hot-Reload trên CPU:** FastAPI nạp artifact `461,4 KB` đúng một lần qua `lifespan` (fail-fast nếu thiếu file), phục vụ Online p50 `3,56 ms` (~242 tin/s) và Batch 50 p50 `16,58 ms` (~2.655 tin/s), đồng thời hỗ trợ `POST /reload` để cập nhật mô hình mới ngay lập tức mà không cần khởi động lại container.
5. **Tự động nạp dữ liệu mới & tái huấn luyện có cổng bảo vệ:** thư mục `data/incoming/` tự động quét mọi file `.csv` / `.tsv` / `.jsonl` mới thả vào; khi chạy lại huấn luyện, hệ thống tự tính lại SHA-256 fingerprint, làm sạch, chọn ngưỡng độc lập trên tập `val` và chỉ cập nhật production khi vượt qua Promotion Gate đa tiêu chí.

**Các công cụ MLOps sử dụng trong dự án:**

| Khía cạnh | Công cụ |
|---|---|
| Quản lý môi trường & dependency | `conda` (`environment.yaml`, Python 3.11), `venv` + `requirements.txt` (pinned), `pyproject.toml` (`src`-layout) |
| Chất lượng mã | `ruff` (lint + format), `pre-commit` (6 hooks tự động) |
| Phiên bản dữ liệu & pipeline | `dvc.yaml` (3 stage `download → preprocess → train`), xác thực SHA-256 (`data_manifest`) |
| Cấu hình | Hydra (`hydra-core`), OmegaConf |
| Theo dõi thí nghiệm & Registry | File-based Atomic Registry (`registry.py`, `promote.py`), `metrics_history.csv`, W&B (tùy chọn) |
| Kiểm thử | `pytest` (`77` tests A→Z trong 11 file, `75` fast offline tests), `httpx` / FastAPI `TestClient` |
| CI/CD | GitHub Actions 2 Job (`test` + Job Summary → `docker` 9 API smoke test trên cổng cô lập `:8001`) |
| Đóng gói & phục vụ | Docker (`python:3.11-slim`, `sms-spam-api:v2`), `docker compose` (`name: sms-spam-v2`, `:8001/:19091/:3001`), FastAPI, Pydantic v2, `uvicorn` |
| Giám sát & phát hiện drift tự động | `scipy.stats` (`ks_2samp` + `chisquare` 3 lớp), `AutoDriftMonitor` (dual-trigger + atomic write + history), `prometheus-client`, Prometheus, Grafana (11 panel + Alerting) |
| Báo cáo & tài liệu | [final_reports/](final_reports/) (báo cáo cuối kỳ + 4 chuyên đề + 9 hình), [reports/](reports/), [CONTRIBUTING.md](CONTRIBUTING.md) |

---

## 3. Dữ liệu

Pipeline tự động tải, kiểm tra toàn vẹn bằng **SHA-256** và hợp nhất **3 nguồn dữ liệu** cấu hình trong [conf/config.yaml](conf/config.yaml):

1. **[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)** (`data/raw/SMSSpamCollection`): `5.574` tin nhắn SMS (`4.827 ham`, `747 spam`), tải tự động từ UCI Archive `.zip`.
2. **[Mendeley Balanced Spam & Smishing Dataset](https://data.mendeley.com/datasets/vmg875v4xs/1)** (`data/raw/Dataset_10191.csv`, DOI `10.17632/vmg875v4xs.1`, CC BY 4.0): `10.191` tin nhắn cân bằng 3 lớp (`3.397 ham`, `3.397 spam`, `3.397 smishing`), xác thực SHA-256 `68f464b4276d...98c33d08e`.
3. **Auto-Ingest Drop-in (`data/incoming/*.{csv,tsv,jsonl}`):** tự động quét mọi file dữ liệu mới được thả vào thư mục `data/incoming/` (chỉ cần 2 cột `label`, `text`) mà không cần sửa mã nguồn.

**Xử lý trùng lặp, xung đột nhãn & chống rò rỉ dữ liệu (`src/spam_detection/preprocess.py`):**

- **Tầng 1 (Offline, chạy trước khi chia tập, xuất [reports/cleaning_report.json](reports/cleaning_report.json)):** giải mã HTML entities (`&lt;#&gt;`, `&amp;`), chuẩn hóa Unicode `NFKC`, loại dòng rỗng/ngắn (`< 2` ký tự) và nhãn ngoài `{"ham", "spam", "smishing"}`. Khử **`6.438` dòng trùng nguyên văn**; áp dụng chiến lược `prefer_more_specific` để tinh chỉnh **`196` dòng** `uci:spam → mendeley:smishing` và loại bỏ **`232` dòng xung đột nhãn mơ hồ**.
- **Tập sạch sau làm sạch:** **`9.095` tin nhắn duy nhất** (`4.888 ham` — `53,74%`, `1.876 spam` — `20,63%`, `2.331 smishing` — `25,63%`), **0 dòng null/rỗng**.
- **Tầng 2 (Online, nhúng trực tiếp trong `sklearn.Pipeline`):** `TextPreprocessor` chuẩn hóa URL, Email, SĐT/đầu số (`has_phone`: `87,34%` ở `smishing` vs `0,16%` ở `ham`), tiền tệ, số và placeholder.

**Chia dữ liệu 3 tập Stratified (`70 / 15 / 15`, `seed = 42`):**

- *Train (`70%` — `6.366` mẫu):* `3.421 ham` / `1.313 spam` / `1.632 smishing` — huấn luyện mô hình và sinh tập tham chiếu ẩn danh `reports/reference_features.csv` (**0% raw SMS**).
- *Validation (`15%` — `1.364` mẫu):* `733 ham` / `282 spam` / `349 smishing` — chọn ngưỡng quyết định đe dọa tối ưu độc lập (`0.60`), không chạm tập test.
- *Test (`15%` — `1.365` mẫu):* `734 ham` / `281 spam` / `350 smishing` — giữ kín hoàn toàn cho báo cáo cuối và Promotion Gate.
- Kiểm chứng thực tế đạt **`0 / 0 / 0` trùng lặp** giữa cả 3 cặp tập `train` / `val` / `test`. Dữ liệu thô (`data/raw/`) và dữ liệu đã xử lý (`data/processed/`) không lưu trong Git mà được tái tạo tự động bằng `python -m spam_detection.data` và `python -m spam_detection.preprocess`.

---

## 4. Mô hình

| Vai trò | Mô hình | Ghi chú |
|---|---|---|
| **Champion (mô hình chính)** | `TextPreprocessor` + TF-IDF + Logistic Regression | `max_features=8000`, `ngram_range=[1,2]`, `sublinear_tf=True`, `C=10.0`, `class_weight="balanced"` |
| **Đối chứng (Baseline)** | `TextPreprocessor` + TF-IDF + Multinomial Naive Bayes | Dùng chung pipeline tiền xử lý và TF-IDF (`alpha=0.1`) |

Quy tắc ra quyết định 3 lớp áp dụng ngưỡng trên xác suất đe dọa `P(threat) = P(spam) + P(smishing)`: nếu `P(threat) >= threshold` thì gán nhãn đe dọa có xác suất cao hơn (`smishing` vs `spam`), ngược lại gán `ham`. Ngưỡng được `select_best_threshold()` tự động chọn trên tập `val` với ràng buộc `min_ham_specificity >= 0.98` → **`0.60`**.

**Kết quả đánh giá trên tập Test kín (`1.365` mẫu, `seed = 42`, ngưỡng `val = 0.60`):**

| Mô hình | **Macro-F1** | Weighted-F1 | Ham Specificity | Spam F1 | Smishing F1 | ROC-AUC (OvR) | PR-AUC (Macro) | Log Loss | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prep + TF-IDF + Logistic Regression** | **0.9647** | **0.9743** | **0.9959** | **0.9397** | **0.9598** | **0.9939** | **0.9846** | **0.0975** | **0.9744** |
| Prep + TF-IDF + Multinomial NB | 0.9511 | 0.9648 | 0.9946 | 0.9181 | 0.9413 | 0.9896 | 0.9763 | 0.1580 | 0.9648 |

Ma trận nhầm lẫn 3×3 của `logreg` trên tập Test (`0/350` tin lừa đảo `smishing` bị lọt sang `ham`; chỉ `3/734` tin `ham` bị chặn nhầm — chi tiết xem [reports/evaluation_report.md](reports/evaluation_report.md)):

| True \ Pred | `ham` | `spam` | `smishing` |
|---|---:|---:|---:|
| **`ham`** | **731** | 2 | 1 |
| **`spam`** | 5 | **265** | 11 |
| **`smishing`** | **0** | 16 | **334** |

**Chỉ số đánh giá:**

- *Mô hình:* `Macro-F1`, `Weighted-F1`, `Ham Specificity`, `Spam F1`, `Smishing F1`, `ROC-AUC (OvR)`, `PR-AUC (Macro)`, `Log Loss` và Đường cong học (*Learning Curve* ở 25% / 50% / 75% / 100% tập train: `0.9322 → 0.9456 → 0.9524 → 0.9647`).
- *Vận hành:* kích thước artifact `models/model.joblib` = **`461,4 KB`**; độ trễ Online p50 **`3,56 ms`** / p95 **`6,68 ms`** (~242 tin/s); Batch 50 p50 **`16,58 ms`** (~2.655 tin/s, ~11×).

---

## 5. Môi trường làm việc

Toàn bộ hệ thống chạy cục bộ thuần CPU bằng Python / Docker Desktop và `docker compose`, không yêu cầu GPU và không phụ thuộc cloud.

- **Phát triển:** Python `3.11` (`environment.yaml`, `Dockerfile`, CI) / `.venv` với `requirements.txt` đã pin phiên bản; `pre-commit` chạy 6 hook (`ruff`, `ruff-format`, `check-yaml`, `check-added-large-files`, `trailing-whitespace`, `end-of-file-fixer`) trước mỗi commit; `pytest` chạy cục bộ và trên GitHub Actions.
- **CI/CD (GitHub Actions):** workflow [ci.yaml](.github/workflows/ci.yaml) (`permissions: contents: read`) chạy tự động khi `push` hoặc mở Pull Request vào `main` với 2 job nối tiếp:
  1. Job `test`: kiểm tra `ruff`, tải & tiền xử lý dữ liệu, chạy `pytest -v` (`77` tests A→Z), kiểm tra cả 2 cấu hình `docker compose config -q` (`v2` & `offline`), huấn luyện 3 lớp, đẩy [reports/evaluation_report.md](reports/evaluation_report.md) lên Job Summary và upload artifacts `reports` + `model`.
  2. Job `docker` (`needs: test`): tải lại đúng artifact `model` & `reports` từ Job 1 (**không train lại**), build image `sms-spam-api:v2` và chạy container kiểm thử sống (**smoke test**) đủ **9 endpoint** (`/health`, `/model`, `POST /reload`, `/metrics`, `/drift`, `POST /drift/check`, `GET /drift/history`, `/predict`, `/predict/batch`).
- **Triển khai local (`docker-compose.yml`):** khởi chạy đồng thời 3 dịch vụ tự host.

| Service | Container (`sms_v2`) | Cổng (`sms_v2`) | Vai trò |
|---|---|---:|---|
| `api_v2` (`sms-spam-api:v2`) | `sms-spam-v2-api` | `8001` (`API_PORT`) | Phục vụ 9 endpoint + `AutoDriftMonitor` chạy nền (log/drift tách riêng `*_v2`) |
| `prometheus_v2` | `sms-spam-v2-prometheus` | `19091` (`PROMETHEUS_PORT`) | Scrape `http://api_v2:8000/metrics` mỗi 15 giây theo `monitoring_v2/prometheus.yml` |
| `grafana_v2` | `sms-spam-v2-grafana` | `3001` (`GRAFANA_PORT`) | Tự động nạp `Prometheus v2`, dashboard 11 panel `monitoring_v2/grafana/dashboards/sms_spam_v2.json` & `alerts.yml` (`admin`/`admin`) |

**Cài đặt môi trường phát triển** (chạy từ thư mục gốc của repo):

```bash
git clone https://github.com/KLCuong863/SMS-Spam-Detection.git
cd SMS-Spam-Detection

# Cách 1 – conda (Python 3.11)
conda env create -f environment.yaml && conda activate sms-spam

# Cách 2 – venv + pip (nếu không cài conda)
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

pre-commit install                   # cài 6 git hooks cục bộ
python -m spam_detection.data        # tải UCI + Mendeley (xác thực SHA-256) + quét data/incoming/
python -m spam_detection.preprocess  # làm sạch 2 tầng + chia 70/15/15 -> data/processed/
python -m spam_detection.train       # huấn luyện 3 lớp, chọn ngưỡng Val, chạy Promotion Gate
ruff check . && ruff format --check .
pytest -v                            # chạy trọn 77 bài kiểm thử A->Z (hoặc: pytest -v -m "not slow")
uvicorn spam_detection.api:app --host 0.0.0.0 --port 8000   # Swagger UI tại http://localhost:8000/docs
```

*(Tùy chọn: copy `.env.example` sang `.env` để cấu hình `MODEL_PATH`, `REQUEST_LOG_PATH`, `DRIFT_REPORT_PATH` hoặc `WANDB_API_KEY` khi bật `wandb.enabled=true`.)*

**Gọi thử API Online, Batch & Hot-Reload:**

```bash
curl http://localhost:8000/health
curl http://localhost:8000/model

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "URGENT! Your mobile won a 2000 pound bonus prize. Call 09066362231 NOW"}'

curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["WINNER!! Claim your free prize now", "Are we still meeting for lunch?"]}'

curl -X POST http://localhost:8000/reload   # nạp nóng models/model.joblib mới không cần restart
```

**Chạy bằng `docker compose`** (nhánh `sms_v2` dùng project `sms-spam-v2`, 3 container tách biệt `sms-spam-v2-{api,prometheus,grafana}`, image `sms-spam-api:v2`, thư mục `monitoring_v2/` và cổng `8001`/`19091`/`3001` hoàn toàn độc lập với cụm v1 `8000`/`19090`/`3000`; chạy `python -m spam_detection.train` trước để có `models/model.joblib`):

```bash
docker compose up -d --build   # API :8001, Prometheus :19091, Grafana :3001
docker compose ps
docker compose down
```

**Triển khai qua Docker Registry và HTTP file server trong LAN:** Docker images được lấy từ registry nội bộ qua LAN. Model ZIP và cấu hình được máy B tự tải từ HTTP file server trên máy A; không cần chép thư mục deployment sang B. Máy B không cần Internet, nhưng cần kết nối LAN tới A.

Hướng dẫn từng bước cho người mới, gồm chuẩn bị Windows/WSL2, cấu hình registry HTTP, chạy máy A/B và kiểm tra API/Prometheus/Grafana: [docs/lan-deployment-guide.md](docs/lan-deployment-guide.md).

```bash
# 1. Máy registry trong LAN (lần đầu): cần Docker và Internet để lấy registry:2
bash scripts/start_lan_registry.sh
# Lấy IP LAN của máy này, ví dụ 192.168.1.20

# 2. Trên máy registry, máy build A và máy chạy B:
# Cho phép Docker truy cập HTTP registry 192.168.1.20:1111 trong Docker Engine settings,
# rồi restart Docker. Xem hướng dẫn ngay dưới đây.

# 3. Máy build A: cần models/model.joblib, Docker Buildx, Internet và LAN tới registry
REGISTRY_HOST=192.168.1.20:1111 \
  bash scripts/export_offline_deployment.sh /path/to/sms-lan-deployment

# 4. Máy A: mở HTTP file server để B tự lấy installer, model và cấu hình.
bash scripts/serve_lan_deployment.sh /path/to/sms-lan-deployment

# 5. Máy B: cần Docker + Compose v2, curl và LAN tới A.
# Thay IP ví dụ bằng IP LAN thật của A; chạy từ thư mục muốn lưu deployment.
curl -fsS http://192.168.1.20:2222/install.sh -o /tmp/sms-lan-install.sh
bash /tmp/sms-lan-install.sh http://192.168.1.20:2222
```

### Cấu hình Docker để dùng registry HTTP

Registry và file server HTTP không mã hóa lưu lượng, cũng không có đăng nhập trong cấu hình mẫu này. Chỉ dùng trong LAN tin cậy, không mở cổng `1111`/`2222` ra Internet; dừng file server sau khi B cài xong. **Mỗi máy chạy Docker cần khai báo đúng địa chỉ registry là insecure registry**; nếu không, Docker sẽ mặc định thử HTTPS và việc push/pull sẽ lỗi.

- **Docker Desktop (Mac/Windows):** mở **Settings → Docker Engine**, thêm địa chỉ vào JSON, ví dụ `"insecure-registries": ["192.168.1.20:1111"]`, giữ nguyên các thiết lập JSON đang có, chọn **Apply & Restart**.
- **Docker Engine trên Linux:** thêm cùng khóa `insecure-registries` vào `/etc/docker/daemon.json`, sau đó restart Docker Engine.
- Máy registry, máy build A và máy triển khai B đều cần cài đặt này. Buildx builder của script cũng được cấu hình cho HTTP registry.

`scripts/start_lan_registry.sh` khởi chạy registry trên cổng `1111`. Trên máy build A, `scripts/export_offline_deployment.sh` luôn build/push API cho `linux/amd64` và `linux/arm64`, mirror Prometheus/Grafana cho hai kiến trúc và gom manifest đa kiến trúc trong registry. Docker trên B tự chọn biến thể phù hợp. Script cũng tạo `deployment-assets.tar.gz`, chỉ chứa model ZIP và cấu hình. `scripts/serve_lan_deployment.sh` phục vụ installer và gói này trên cổng `2222`; B tải chúng tự động rồi pull images qua cổng `1111`.

`install.sh` nhận URL HTTP file server, tải model/config vào thư mục `sms-lan-deployment` trên B, pull ba image từ registry, kiểm tra/cài model bằng SHA-256 (có hỗ trợ `--expected-sha256` & chặn Zip Bomb) và chạy API (`:8000`, chế độ thuần dự đoán `DRIFT_AUTO_ENABLED=false`, `REQUEST_LOG_PATH=""`), Prometheus (`:19090`, tùy biến qua `PROMETHEUS_PORT`) cùng Grafana (`:3000`). Grafana tắt plugin preinstall và kiểm tra cập nhật qua mạng. Mở firewall cho TCP `1111` (registry) và `2222` (file server) từ LAN. Cấu hình manifest đa kiến trúc dựa trên Docker Buildx; việc build/push thực tế cần xác nhận với Docker daemon và registry LAN cụ thể.

Khi chỉ cập nhật model, có thể chuyển ZIP model mới và cài lại vào `models/model.joblib`, sau đó gọi `POST /reload`; không cần chuyển lại image nếu code/dependencies không đổi.

**Pipeline dữ liệu (`dvc.yaml`):** định nghĩa chuẩn **3 stage** phụ thuộc nhau: `download` (`data.py`) → `preprocess` (`preprocess.py`, sinh `data/processed/{train,val,test}.csv` và `reports/cleaning_report.json`) → `train` (`train.py`, sinh `models/model.joblib` và `reports/metrics.json`). Có thể chạy bằng `dvc repro` khi cài `dvc`.

**Giám sát Drift 3 lớp Tự Động Cập Nhật & Rollback:** API chỉ ghi 5 đặc trưng số ẩn danh (`n_chars`, `n_words`, `digit_ratio`, `upper_ratio`, `has_url`) và nhãn dự đoán (**0% raw SMS**). `AutoDriftMonitor` (`drift_monitor.py`) chạy nền trong `lifespan` tự động cập nhật `drift_latest.json` (ghi nguyên tử `os.replace`), `drift_history.jsonl`, các Prometheus gauges chi tiết và Grafana mỗi khi có thêm `50` mẫu dự đoán mới hoặc mỗi `60s` (với guardrail `min_samples=30`, `cooldown=10s`, no-op skip). Cũng hỗ trợ kích hoạt tức thì qua `POST /drift/check`, xem lịch sử `GET /drift/history`, chạy CLI watch (`python -m spam_detection.drift --watch`), và theo dõi dữ liệu gán nhãn mới trong `data/incoming/` bằng `python -m spam_detection.retrain_watcher --reload-url http://localhost:8001`:

```bash
curl -X POST http://localhost:8001/drift/check
curl http://localhost:8001/drift
curl "http://localhost:8001/drift/history?limit=20"
python -m spam_detection.promote --run-id <previous_run_id> --force
curl -X POST http://localhost:8001/reload
```

**Trạng thái mã nguồn & Kiểm thử:** toàn bộ 12 module trong `src/spam_detection/` (`data`, `preprocess`, `model`, `evaluate`, `registry`, `promote`, `drift`, `drift_monitor`, `retrain_watcher`, `model_transfer`, `train`, `api`) đã hoàn thiện và kiểm chứng qua **`77/77` tests PASSED** (`75` fast offline tests).

- Kiến trúc tổng thể & CI/CD `sms_v2`: xem [docs/SYSTEM_ARCHITECTURE_V2.md](docs/SYSTEM_ARCHITECTURE_V2.md).
- So sánh cập nhật chi tiết từ `v1` lên `sms_v2`: xem [docs/CHANGELOG_V1_TO_V2.md](docs/CHANGELOG_V1_TO_V2.md).
- Thiết kế & đánh giá 10 trường hợp Online → Offline Failover: xem [docs/ONLINE_OFFLINE_FAILOVER_DESIGN.md](docs/ONLINE_OFFLINE_FAILOVER_DESIGN.md).
- Hướng dẫn triển khai LAN / Offline (`1111`/`2222`): xem [docs/lan-deployment-guide.md](docs/lan-deployment-guide.md).

- Quy trình nhánh, Pull Request và quy ước commit: xem [CONTRIBUTING.md](CONTRIBUTING.md).
- Bộ báo cáo cuối kỳ tổng hợp & 4 chuyên đề kỹ thuật: xem [final_reports/README.md](final_reports/README.md) và [final_reports/FINAL_REPORT.md](final_reports/FINAL_REPORT.md).

---

## 6. Kiến trúc

![Kiến trúc tổng thể hệ thống MLOps](final_reports/figures/06_system_architecture.png)

![Luồng Pipeline MLOps 6 bước](final_reports/figures/09_mlops_pipeline_lifecycle.png)

Chi tiết đặc tả 6 bước Stage Contract, Ma trận 10 Failure Modes, Decision Log và Sequence Diagram xem tại [final_reports/03_PIPELINE_AND_ARCHITECTURE.md](final_reports/03_PIPELINE_AND_ARCHITECTURE.md).

**Vòng huấn luyện lại khép kín:** Data Drift (`sms_drift_detected = 1`) đóng vai trò là cảnh báo theo dõi sớm (*Warning*). Khi thả dữ liệu gán nhãn mới vào `data/incoming/` và chạy `python -m spam_detection.train`, hệ thống tự động nạp đa nguồn → làm sạch khử trùng (`0% overlap`) → chia `70/15/15` → chọn ngưỡng trên `val` → đưa ứng viên qua **Promotion Gate đa tiêu chí** (`macro_f1 >= prod` **và** `ham_specificity >= 0.95`) → ghi nguyên tử `models/model.joblib` & `production.json` → gọi `POST /reload` để API nạp nóng bản mới không downtime (hoặc từ chối giữ nguyên bản cũ nếu ứng viên không đạt cổng).

---

## 7. Cấu trúc thư mục

```text
├── .github/workflows/ci.yaml      # CI 2 job: test (ruff, preprocess, 77 pytest, compose v2+offline, train, summary) -> docker (9 API smoke)
├── .pre-commit-config.yaml        # 6 git hooks (ruff, ruff-format, check-yaml, large-files, whitespace, eof)
├── .env.example                   # mẫu biến môi trường tùy chọn (MODEL_PATH, REQUEST_LOG_PATH, WANDB_API_KEY)
├── .gitignore / .dockerignore / .dvcignore
├── CONTRIBUTING.md                # quy trình nhánh, PR, commit
├── WORKLOG_TODO.md                # nhật ký công việc & quy tắc đồng bộ báo cáo
├── conf/config.yaml               # cấu hình tập trung toàn hệ thống (Hydra)
├── data/
│   ├── incoming/                  # thả file .csv/.tsv/.jsonl mới để tự động nạp & làm sạch
│   ├── raw/                       # dữ liệu thô tải về (không commit)
│   └── processed/                 # train.csv, val.csv, test.csv đã làm sạch (không commit)
├── demo/                          # bộ 30 mẫu unseen 3 lớp (demo_test.csv, demo_api_payloads.json)
├── docs/                          # SYSTEM_ARCHITECTURE_V2.md, CHANGELOG_V1_TO_V2.md, ONLINE_OFFLINE_FAILOVER_DESIGN.md, lan-deployment-guide.md
├── dvc.yaml                       # đồ thị 3 stage DVC: download -> preprocess -> train
├── Dockerfile                     # image suy luận CPU python:3.11-slim
├── docker-compose.yml             # cụm v2 cô lập: API (:8001) + Prometheus (:19091) + Grafana (:3001)
├── docker-compose.offline.yml     # cụm Offline/LAN chỉ dự đoán (DRIFT_AUTO_ENABLED=false, REQUEST_LOG_PATH="")
├── environment.yaml               # môi trường conda Python 3.11
├── requirements.txt               # dependency pin version
├── pyproject.toml                 # cấu hình package src-layout, ruff & pytest
├── final_reports/                 # bộ báo cáo cuối kỳ (FINAL_REPORT.md, 4 chuyên đề 01..04 & 9 figures)
├── models/                        # model.joblib, candidates/, registry/production.json (không commit)
├── monitoring/
│   ├── prometheus.yml             # cấu hình scrape /metrics mỗi 15s
│   └── grafana/                   # provisioning datasource & dashboard 5 panel (Threat Ratio)
├── reports/                       # cleaning_report.json, metrics.json, evaluation_report.md, project_report.md, presentation_script.md
├── src/spam_detection/
│   ├── __init__.py                # hằng số LABELS = ("ham", "spam", "smishing")
│   ├── data.py                    # tải đa nguồn (UCI + Mendeley SHA-256 + data/incoming/), chia 70/15/15
│   ├── preprocess.py              # tiền xử lý 2 tầng: clean_dataset() offline + TextPreprocessor trong Pipeline
│   ├── model.py                   # xây dựng Pipeline(prep -> tfidf -> logreg / naive_bayes)
│   ├── evaluate.py                # chỉ số 3 lớp, chọn ngưỡng trên Val, Learning Curve, xuất báo cáo Markdown
│   ├── registry.py                # file-based Model Registry ghi nguyên tử (os.replace) & history.jsonl
│   ├── promote.py                 # Promotion Gate đa tiêu chí (macro_f1 & min_ham_specificity) + rollback CLI
│   ├── drift.py                   # kiểm định KS 2 mẫu + Chi-square 3 lớp, ghi nguyên tử, lịch sử & --watch
│   ├── drift_monitor.py           # AutoDriftMonitor chạy nền (dual-trigger request_count/interval + guardrails)
│   ├── retrain_watcher.py         # theo dõi data/incoming/ tự chạy train + Promotion Gate + POST /reload
│   ├── model_transfer.py          # đóng gói/cài sms-model.zip (SHA-256, --expected-sha256, Zip Bomb guard, os.replace)
│   ├── train.py                   # nhạc trưởng Hydra nối toàn bộ luồng offline + hook auto-reload
│   └── api.py                     # FastAPI 9 endpoint (/health, /model, /reload, /predict, /batch, /metrics, /drift, /drift/check, /drift/history)
└── tests/                         # 77 bài kiểm thử A->Z tự động (11 file)
    ├── conftest.py
    ├── test_data.py
    ├── test_preprocess.py
    ├── test_model.py
    ├── test_train.py
    ├── test_registry_promote.py
    ├── test_drift.py
    ├── test_drift_monitor.py
    ├── test_retrain_watcher.py
    ├── test_model_transfer.py
    ├── test_e2e_v2.py
    └── test_api.py
```

---

## 8. Thành viên

| Thành viên | MSSV | Phụ trách chính |
|---|---|---|
| **Khổng Lê Cường** | `20260095E` | Môi trường & Nền tảng: thiết lập repo, `pyproject.toml`, `environment.yaml`, `requirements.txt`, `pre-commit`/`ruff`, kiến trúc Pipeline 6 bước, tổng hợp `README.md` & bộ báo cáo cuối kỳ |
| **Ngô Việt Bắc** | `20260102E` | Dữ liệu, Tiền xử lý & Huấn luyện: `data.py` (đa nguồn SHA-256 + `data/incoming/`), `preprocess.py` 2 tầng, `model.py`, `evaluate.py` (3 lớp, chọn ngưỡng `val`, Learning Curve), `train.py` (Hydra), `registry.py` & `promote.py` |
| **Nguyễn Thế Anh** | `20260266E` | Serving & Observability: FastAPI 7 endpoint + `POST /reload` (`api.py`), log ẩn danh 0% raw SMS, `Dockerfile`, `docker-compose.yml`, Prometheus & Grafana Dashboard 5 panel |
| **Hà Ngọc Huy** | `20260084E` | Kiểm thử, Drift & CI/CD: bộ `50` bài kiểm thử (`tests/`), `drift.py` (KS 2 mẫu + Chi-square 3 lớp), xuất báo cáo tự động, `dvc.yaml` & GitHub Actions 2 Job (`ci.yaml`) |
