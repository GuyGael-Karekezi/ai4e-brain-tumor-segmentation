# Build from the repository root:
# docker build -f experiments/guy-elvis/ui/Dockerfile -t ijulu-ui .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    OMP_NUM_THREADS=2 \
    MALLOC_ARENA_MAX=2

RUN useradd --create-home --uid 1000 appuser
WORKDIR /app/experiments/guy-elvis/ui

COPY experiments/guy-elvis/ui/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir "torch>=2.5.1" --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=appuser experiments/guy-elvis/baseline_inference.py ../baseline_inference.py
COPY --chown=appuser experiments/guy-elvis/ui/ ./
RUN chown -R appuser:appuser /app

USER appuser
EXPOSE 7860
CMD ["python", "serve.py", "--host", "0.0.0.0"]
