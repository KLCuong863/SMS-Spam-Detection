# Công việc: Thiết lập repository và môi trường

**Người phụ trách:** Khổng Lê Cường (20260095E)
**Nhánh:** `feat/cuong-env`

## Mục tiêu

Repo sạch, clone về máy mới chỉ cần vài lệnh là cài được môi trường, pre-commit và lint hoạt động.

## File sở hữu

- `environment.yaml`
- `requirements.txt`
- `pyproject.toml`
- `.gitignore`
- `.dockerignore`
- `.pre-commit-config.yaml`
- Phần "Tạo môi trường" và "Cấu trúc thư mục" trong `README.md`

## Các bước

### 1. Pin phiên bản thư viện
- Chạy `pip freeze` trong môi trường đang dùng.
- Viết `requirements.txt` với version cố định cho:
  `scikit-learn`, `hydra-core`, `omegaconf`, `fastapi`, `uvicorn`, `pydantic`, `joblib`, `pandas`, `pytest`, `httpx`, `ruff`, `pre-commit`.
- Ghi chú rõ package nào chỉ dùng cho dev (pytest, ruff, pre-commit).

### 2. Môi trường conda
- `environment.yaml`: `name: sms-spam`, Python 3.11, mục `pip:` trỏ đến `requirements.txt`.
- Kiểm tra trên máy sạch:
  ```bash
  conda env create -f environment.yaml
  conda activate sms-spam
  ```

### 3. Package src-layout
- `pyproject.toml` khai báo package `spam_detection` trong `src/`.
- Cấu hình:
  - `[tool.ruff]`: `line-length`, `target-version = "py311"`.
  - `[tool.pytest.ini_options]`: `testpaths = ["tests"]`, `pythonpath = ["src"]`.
- Kiểm tra:
  ```bash
  pip install -e .
  python -c "import spam_detection"
  ```

### 4. File bỏ qua
- `.gitignore` phải chứa: `data/`, `models/`, `outputs/`, `reports/*.png`, `.venv/`, `__pycache__/`, `*.egg-info/`, `.env`.
- `.dockerignore` loại: `.git`, `data/`, `outputs/`, `.venv/`, `__pycache__/`, `tests/`.
- **Không** loại `models/` và `src/` trong `.dockerignore`.
- Kiểm tra: sau khi train, `git status` không hiện file trong `data/`, `models/`, `outputs/`.

### 5. Pre-commit
- `.pre-commit-config.yaml` gồm:
  - `ruff` (lint, `--fix`),
  - `ruff-format`,
  - từ `pre-commit/pre-commit-hooks`: `trailing-whitespace`, `end-of-file-fixer`, `check-yaml`, `check-added-large-files`.
- Chạy:
  ```bash
  pre-commit install
  pre-commit run --all-files
  ```
  Tất cả hook phải pass.

### 6. Quản lý repo
- Điền link `https://github.com/KLCuong863/SMS-Spam-Detection` vào file Excel của môn học.
- Viết `CONTRIBUTING.md` ngắn, sao chép quy trình nhánh và PR từ `00_nguyen_tac_chung.md`.

## Tiêu chí hoàn thành

- [ ] Clone repo mới, chạy 3 lệnh setup không lỗi.
- [ ] `pre-commit run --all-files` pass.
- [ ] `git status` sạch sau khi chạy các bước khác.
- [ ] Link đã điền vào Excel.

## Phối hợp

- Push `requirements.txt` cho Bắc trước **cuối buổi sáng ngày 1**.
- Báo Anh khi `.dockerignore` xong để Anh kiểm tra build.
