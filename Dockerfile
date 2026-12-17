FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/models/model.joblib

WORKDIR /app

# Install dependencies first to leverage Docker layer cache
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy source code, config and the trained model
COPY pyproject.toml .
COPY src/ src/
COPY conf/ conf/
RUN pip install --no-deps .
COPY models/ models/

EXPOSE 8000

CMD ["uvicorn", "spam_detection.api:app", "--host", "0.0.0.0", "--port", "8000"]
