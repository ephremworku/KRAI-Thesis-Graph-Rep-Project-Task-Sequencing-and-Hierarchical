FROM python:3.11-slim

WORKDIR /app

# System deps (psycopg2-binary ships wheels, so we only need minimal libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860

# Gradio binds to 0.0.0.0:7860 (see app.py)
CMD ["python", "app.py"]
