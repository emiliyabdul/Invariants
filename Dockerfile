# Stage 1 builds every data file with Snakemake from data/raw (train.csv; unique_m.csv is
# downloaded from UCI, CC BY 4.0, if missing). Stage 2 ships only the API, the frontend and the data.
FROM python:3.11-slim AS pipeline
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl
WORKDIR /app
COPY docker/requirements-pipeline.txt docker/requirements-pipeline.txt
COPY demo/requirements.txt demo/requirements.txt
RUN pip install -r docker/requirements-pipeline.txt -r demo/requirements.txt
COPY Snakefile ./
COPY src src
COPY demo demo
COPY data/raw data/raw
RUN snakemake --cores all

FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
RUN pip install fastapi uvicorn numpy && useradd --system --no-create-home app
WORKDIR /app
COPY --from=pipeline /app/demo/__init__.py /app/demo/api.py /app/demo/names.py demo/
COPY --from=pipeline /app/demo/out/materials.json demo/out/materials.json
COPY --from=pipeline /app/results/data/X_pca.npy results/data/X_pca.npy
COPY --from=pipeline /app/demo/frontend/data demo/frontend/data
COPY --from=pipeline ["/app/demo/frontend/Invariants Demo v2.dc.html", "/app/demo/frontend/support.js", "demo/frontend/"]
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import os, urllib.request as u; u.urlopen('http://127.0.0.1:%s/summary' % os.environ.get('PORT', '8000'), timeout=4)"
# Render injects PORT; default 8000 elsewhere
CMD ["sh", "-c", "exec uvicorn demo.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
