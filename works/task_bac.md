# Công việc: Dữ liệu và huấn luyện

**Người phụ trách:** Ngô Việt Bắc (20260102E)
**Nhánh:** `feat/bac-data-train`

## Mục tiêu

Pipeline dữ liệu và huấn luyện chạy end-to-end, cho metric tái lập được, cấu hình tách hoàn toàn khỏi code.

## File sở hữu

- `src/spam_detection/data.py`
- `src/spam_detection/model.py`
- `src/spam_detection/evaluate.py`
- `src/spam_detection/train.py`
- `conf/config.yaml`

## Các bước

### 1. `data.py`
- `download(raw_dir)`:
  - Tải `https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip` (dùng `urllib` hoặc `requests`).
  - Giải nén vào `data/raw/`.
  - Nếu `SMSSpamCollection` đã có thì bỏ qua.
- `load_data(path)`:
  - Đọc file tab-separated: `sep="\t"`, `header=None`, đặt tên cột `label`, `text`.
  - Kết quả đúng 5.574 dòng.
- `split(df, test_size, seed)`:
  - `train_test_split(..., stratify=df["label"], random_state=seed)`.
  - Kết quả: 4.459 train, 1.115 test.
- Khối `if __name__ == "__main__":` chạy download, load và in số dòng.

### 2. `model.py`
- `build_pipeline(name, cfg)` trả về `Pipeline([("tfidf", TfidfVectorizer(...)), ("clf", ...)])`.
- `logreg`: `LogisticRegression(C=cfg.C, max_iter=cfg.max_iter, random_state=seed)`.
- `naive_bayes`: `MultinomialNB(alpha=cfg.alpha)`.
- TF-IDF **phải** nằm trong pipeline để chỉ fit trên tập train.

### 3. `evaluate.py`
- `evaluate(y_true, y_pred, y_proba)` trả về dict gồm:
  - `precision`, `recall`, `f1` cho lớp `spam` (`pos_label="spam"`),
  - `accuracy` (chỉ tham khảo),
  - `confusion_matrix`.
- Không in ra màn hình. Việc in do `train.py` đảm nhiệm.

### 4. `train.py`
- Dùng decorator:
  ```python
  @hydra.main(config_path="../../conf", config_name="config", version_base=None)
  ```
- Với mỗi model trong config: fit trên train, đánh giá trên test.
- Ghi file:
  - `reports/metrics.json`: kết quả cả hai model.
  - `reports/metrics_history.csv`: thêm một dòng mỗi lần chạy, kèm timestamp.
  - `reports/confusion_matrix_<model>.csv`.
- Lưu `models/model.joblib` với model được chọn trong `train.serve_model`, dạng dict `{"pipeline", "model_name", "threshold"}`.
- Nếu `wandb.enabled=true`: import trong `try`, log metric. Thiếu API key hoặc chưa cài wandb thì in cảnh báo và tiếp tục, không crash.

### 5. `conf/config.yaml`

```yaml
seed: 42
test_size: 0.2
threshold: 0.5

features:
  max_features: 5000
  ngram_range: [1, 2]
  lowercase: true
  sublinear_tf: true

models:
  logreg:
    C: 10.0
    max_iter: 1000
  nb:
    alpha: 0.1

train:
  serve_model: logreg

wandb:
  enabled: false
```

Tên key phải khớp với ví dụ override trong README (`models.logreg.C`, `features.max_features`, `train.serve_model`).

### 6. Kiểm chứng
- Chạy `python -m spam_detection.train` hai lần liên tiếp, metric phải giống nhau.
- Chạy override:
  ```bash
  python -m spam_detection.train models.logreg.C=1.0 features.max_features=3000 train.serve_model=naive_bayes
  ```
- So với bảng "Kết quả thực tế" trong README. Nếu khác, báo nhóm để cập nhật.

## Tiêu chí hoàn thành

- [ ] F1 LR ≈ 0,9437 và F1 NB ≈ 0,9333 (hoặc đã thống nhất cập nhật README).
- [ ] `models/model.joblib` load được bằng `joblib.load`.
- [ ] Các lệnh override trong README chạy không lỗi.

## Phối hợp

- Push `data.py` và `model.py` trong **ngày 1** để Huy viết test.
- Báo Anh tên artifact và cấu trúc dict trong `model.joblib`.
