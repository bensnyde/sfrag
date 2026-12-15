# One image for both the embedding Job and the query API.
# Default build is slim: embeddings go through the LiteLLM proxy, so no torch or model weights.
#   docker build -t sfrag .
# To pull the base image via Artifactory's Docker Hub proxy:
#   docker build --build-arg PYTHON_IMAGE=artifactory.example.com/combined_docker_local/library/python:3.12-slim -t sfrag .
# To embed in-process instead (EMBEDDING_PROVIDER=local):
#   docker build --build-arg INCLUDE_LOCAL_MODEL=true --build-arg EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 -t sfrag .
ARG PYTHON_IMAGE=python:3.12-slim
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf

# git is used by the Job's init container to check out the Sales Cloud repo.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-local.txt ./
RUN pip install -r requirements.txt

ARG INCLUDE_LOCAL_MODEL=false
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN if [ "$INCLUDE_LOCAL_MODEL" = "true" ]; then \
      pip install torch --index-url https://download.pytorch.org/whl/cpu \
      && pip install -r requirements-local.txt \
      && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"; \
    fi
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY sfrag ./sfrag

RUN useradd --uid 10001 --create-home app \
 && mkdir -p /opt/hf \
 && chown -R 10001:10001 /opt/hf
USER 10001

# Default: run the API. The Job overrides the command with `python -m sfrag.ingest`.
EXPOSE 8080
CMD ["uvicorn", "sfrag.api:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
