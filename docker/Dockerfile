FROM python:3.12-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
ARG TORCH_VERSION=2.7.1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DAYDREAM_STATE_DIR=/state \
    DAYDREAM_DEVICE=auto

WORKDIR /app

RUN pip install --upgrade pip && \
    pip install --index-url "${TORCH_INDEX_URL}" "torch==${TORCH_VERSION}"

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-deps -e . && \
    pip install "fastapi>=0.115" "httpx>=0.27" "uvicorn[standard]>=0.30"

EXPOSE 8105

ENTRYPOINT ["daydream"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8105"]
