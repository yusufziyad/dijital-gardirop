FROM python:3.12-slim AS temel
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ayarlar.json .
COPY gardirop gardirop
COPY backend backend
COPY arayuz arayuz
COPY ornek_fotolar ornek_fotolar

FROM python:3.12-slim AS worker
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app HF_HOME=/modeller
COPY requirements.txt requirements-model.txt ./
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt -r requirements-model.txt
COPY ayarlar.json .
COPY gardirop gardirop
COPY backend backend
CMD ["python", "-m", "backend.worker"]
