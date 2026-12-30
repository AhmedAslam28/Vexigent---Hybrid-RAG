# One image for every service (backend / frontend / voice); compose picks the command.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    DATA_DIR=/data

# ffmpeg: Whisper / pydub audio decoding. libgl/libglib: OpenCV frame extraction.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU torch first so sentence-transformers / whisper don't pull the CUDA build.
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the small open models into the image so containers start offline.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY backend/ backend/
COPY frontend/ frontend/
COPY voice/ voice/
COPY eval/ eval/

RUN useradd --create-home --uid 10001 vex && mkdir -p /data && chown -R vex /data /models
USER vex

EXPOSE 8000 7860 5000
WORKDIR /app/backend
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
