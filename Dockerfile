FROM python:3.12-slim
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/data/hf MRAG_ASSETS_DIR=/data/assets
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY service service
COPY scripts scripts
EXPOSE 8000
CMD ["sh", "-c", "python scripts/fetch_assets.py && uvicorn service.api:app --host 0.0.0.0 --port 8000"]