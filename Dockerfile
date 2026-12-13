# syntax=docker/dockerfile:1
FROM python:3.12-slim

# Default to lightweight CPU PyTorch wheel so the packaged image runs on any machine.
# For NVIDIA GPU containers, build with:
#   docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 -t bert-demo:gpu .
ARG TORCH_VERSION=2.6.0
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Create non-root runtime user
RUN useradd --create-home --uid 1000 --shell /bin/bash appuser

# 1) Install PyTorch + Python dependencies first for optimal layer caching
COPY requirements.txt ./
RUN pip install --upgrade pip \
    && pip install --index-url "${TORCH_INDEX_URL}" "torch==${TORCH_VERSION}" \
    && pip install -r requirements.txt

# 2) Copy trained model weights & evaluation results (cached separately from app source)
COPY --chown=appuser:appuser BERT_SST2_model_and_results ./BERT_SST2_model_and_results
COPY --chown=appuser:appuser BERT_SQuAD_v1.1_model_and_results ./BERT_SQuAD_v1.1_model_and_results
COPY --chown=appuser:appuser BERT_SWAG_model_and_results ./BERT_SWAG_model_and_results
COPY --chown=appuser:appuser BERT_SST2_improved_model_and_results ./BERT_SST2_improved_model_and_results

# 3) Copy application code & Streamlit configuration
COPY --chown=appuser:appuser .streamlit ./.streamlit
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser demo ./demo
COPY --chown=appuser:appuser app.py ./app.py

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5)" || exit 1

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
