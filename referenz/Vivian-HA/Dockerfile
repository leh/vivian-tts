FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt
COPY vivian_cpu.py vivian_lautung.py zahlen.py vivian_wyoming.py prueflauf.py vivian-int8.npz LICENSE-Paradee README.md ./
USER 65534:65534
EXPOSE 10201
CMD ["python", "vivian_wyoming.py", "--host", "0.0.0.0"]
