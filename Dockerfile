FROM python:3.12-slim AS base
WORKDIR /app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' \
    && useradd --create-home analyst

FROM base AS corpus-sync
COPY requirements.txt .
RUN grep -E '^(pypdf|sentence-transformers)==' requirements.txt | pip install --no-cache-dir -r /dev/stdin
COPY analyst/ analyst/
COPY scripts/ scripts/
USER analyst

FROM base AS ui
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY analyst/ analyst/
COPY scripts/ scripts/
COPY ui.py .
COPY data/brent_monthly.csv data/brent_monthly.csv
RUN install -d -o analyst -g analyst /home/analyst/.cache/huggingface
USER analyst
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('STREAMLIT_SERVER_PORT', '8501') + '/_stcore/health', timeout=3).close()"
CMD ["streamlit", "run", "ui.py", "--server.address=0.0.0.0", "--server.headless=true"]

FROM ui AS telegram
ARG GIT_SHA=local
LABEL org.opencontainers.image.revision=$GIT_SHA
HEALTHCHECK NONE
CMD ["python", "-m", "analyst.telegram_bot"]

FROM ui AS analyst
ARG GIT_SHA=local
LABEL org.opencontainers.image.revision=$GIT_SHA
