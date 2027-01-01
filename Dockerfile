FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.hf-cache

# CPU-only PyTorch keeps the image ~1.5 GB instead of 6+ GB of CUDA wheels.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY forge/ forge/
COPY backend/ backend/
COPY frontend/ frontend/
COPY run.py .

# Pre-download weights into the image so first request is not a 340 MB wait.
# (Remove this layer if you prefer downloading at container start.)
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('distilgpt2')"

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["python", "run.py"]
