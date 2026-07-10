# kb-rag 應用映像：FastAPI 與 Streamlit 共用同一個映像，由 compose 指定啟動指令
FROM python:3.12-slim

# onnxruntime（RapidOCR）在 slim 映像需要 libgomp
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# 先複製依賴描述檔以利用 Docker layer cache：程式碼變動不需重裝依賴
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY . .

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
