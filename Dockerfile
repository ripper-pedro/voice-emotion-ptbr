FROM python:3.10-slim

# System libs required by soundfile (libsndfile) and librosa
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch (~200 MB instead of 2.5 GB CUDA) + runtime dependencies
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0 torchvision==0.21.0 \
 && pip install --no-cache-dir \
    "numpy>=1.26.0,<2.3.0" \
    "scipy>=1.13.0" \
    "scikit-learn>=1.5.0" \
    "pandas>=2.2.0" \
    "librosa>=0.10.2" \
    "soundfile>=0.12.1" \
    "av>=13.0.0" \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.32.0" \
    "python-multipart>=0.0.12"

# Copy application code, bundled sample clips, and trained artifacts
COPY pyproject.toml ./
COPY src/ ./src/
COPY samples/ ./samples/
COPY artifacts/ ./artifacts/

# Install local package without re-downloading dependencies
RUN pip install --no-cache-dir --no-deps -e .

# Hugging Face Spaces expects traffic on port 7860
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn voice_emotion.web.app:app --host 0.0.0.0 --port ${PORT}"]
