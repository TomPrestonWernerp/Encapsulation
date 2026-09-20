FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=600 PIP_RETRIES=10 PIP_RESUME_RETRIES=10 \
    PORT=14541 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib MODEL_BUNDLE_DIR=/models
WORKDIR /app
RUN groupadd --system api && useradd --system --gid api --home-dir /app api
COPY requirements.txt requirements-model.txt ./
RUN python -m pip install -r requirements-model.txt && python -m pip install -r requirements.txt
COPY app ./app
COPY vendor ./vendor
COPY scripts ./scripts
USER api
EXPOSE 14541
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:14541/ready', timeout=3)"
CMD ["python", "-m", "app"]
