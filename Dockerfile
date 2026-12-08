FROM python:3.12-slim AS base
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' \
    && useradd --create-home analyst
COPY analyst/ analyst/
COPY scripts/ scripts/

FROM base AS corpus-sync
RUN grep -E '^(pypdf|sentence-transformers)==' requirements.txt | pip install --no-cache-dir -r /dev/stdin
USER analyst

FROM base AS ui
RUN pip install --no-cache-dir -r requirements.txt
COPY ui.py .
USER analyst
CMD ["streamlit", "run", "ui.py", "--server.address=0.0.0.0", "--server.headless=true"]
