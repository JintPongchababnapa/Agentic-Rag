# Agentic RAG -- portable image (works on any OS with Docker).
#
# The sentence-transformers embedding model is baked into the image at build
# time, so containers need no network to load it and run fully offline for the
# retrieval half. The LLM key is NOT baked in -- pass it at runtime via
# `--env-file .env` (see README).

FROM python:3.11-slim

# No .pyc files, unbuffered stdout (so logs stream in `docker run`).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1. Install CPU-only PyTorch first (avoids pulling ~2GB of CUDA libraries that
#    sentence-transformers' default torch dependency would otherwise bring in).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# 2. Install the rest of the dependencies.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 3. Bake the embedding model into the image cache (needs network at build time).
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# 4. Copy the application code and the knowledge base.
COPY data/ ./data/
COPY src/ ./src/

# Model is cached above; run the HF hub offline at runtime for clean, network-free startup.
ENV HF_HUB_OFFLINE=1

# `docker run <image> "your query"` runs one query; no arg runs all 4 samples.
ENTRYPOINT ["python", "-m", "src.main"]
