FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home analyst
COPY analyst/ analyst/
COPY scripts/ scripts/
COPY ui.py .
USER analyst
CMD ["streamlit", "run", "ui.py", "--server.address=0.0.0.0", "--server.headless=true"]
