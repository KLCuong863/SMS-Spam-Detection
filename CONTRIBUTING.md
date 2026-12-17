# Contributing

Quy trình làm việc của nhóm (chi tiết đầy đủ ở [works/nguyentacchung.md](works/nguyentacchung.md)).

## Nhánh và Pull Request

- Mỗi người làm trên nhánh riêng:
  - `feat/cuong-env` – Khổng Lê Cường: repository và môi trường
  - `feat/bac-data-train` – Ngô Việt Bắc: dữ liệu và huấn luyện
  - `feat/anh-api-docker` – Nguyễn Thế Anh: API và Docker
  - `feat/huy-test-ci` – Hà Ngọc Huy: kiểm thử và CI
- Không push trực tiếp vào `main`. Mọi thay đổi đi qua Pull Request.
- PR cần:
  - ít nhất 1 approval từ thành viên khác,
  - CI xanh (job `test` và `docker` đều pass),
  - không còn conversation chưa resolve.
- Pull `main` ít nhất mỗi ngày một lần để tránh conflict.

## Thiết lập lần đầu

```bash
conda env create -f environment.yaml
conda activate sms-spam
pre-commit install
```

## Trước khi mở PR

```bash
ruff check .
ruff format --check .
pytest -v
```

Không mở PR nếu một trong ba lệnh trên không pass.

## Quy ước commit

- Commit nhỏ, mỗi commit là một việc logic.
- Message tiếng Anh, ngắn gọn, động từ ở đầu, ví dụ `add stratified split in data.py`, `fix empty text validation in api`.
- Không dùng message chung chung như `update`, `fix bug`.

## Không được commit

- Dữ liệu thô `data/`, model đã train `models/`, kết quả Hydra `outputs/`.
- `.env` và mọi file chứa key (ví dụ `WANDB_API_KEY`).

Nếu lỡ commit file nhạy cảm, báo nhóm ngay. Không tự ý force push lên `main`.
