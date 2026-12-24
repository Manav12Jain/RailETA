FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
WORKDIR /opt/rail
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY src src
COPY configs configs
COPY pyproject.toml .
COPY app app
COPY .streamlit/config.toml .streamlit/config.toml
RUN python -m pip install --no-cache-dir . && useradd -m replay
USER replay
EXPOSE 8501 8000
CMD ["python","-m","streamlit","run","app/dashboard.py","--server.address=0.0.0.0"]
