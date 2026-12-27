# SN21 AdTAO miner image (#1/145 deterministic QRF + OOF knot-distance kernel solver).
# Build for validator platform:
#   docker build --platform linux/amd64 -t ghcr.io/<owner>/<repo>:<tag> model/
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r /app/requirements.txt
# Single thread per library and minimal malloc arenas: sandbox caps virtual address space at 3,072 MB
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2 \
    PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
COPY features.py solver.py predict.py /app/
COPY artifacts /app/artifacts
ENTRYPOINT ["python3", "-u", "/app/predict.py"]

LABEL org.opencontainers.image.source="https://github.com/treebigg/sn21-model"
