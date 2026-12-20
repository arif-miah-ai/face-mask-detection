FROM python:3.13-slim AS base
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
FROM base AS api
COPY requirements-api.txt .
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements-api.txt
COPY api api
COPY src src
COPY models models
EXPOSE 8000
CMD ["uvicorn","api.main:app","--host","0.0.0.0","--port","8000"]
FROM base AS ui
COPY requirements-ui.txt .
RUN pip install -r requirements-ui.txt
COPY app.py .
COPY .streamlit .streamlit
COPY results results
EXPOSE 8501
CMD ["streamlit","run","app.py","--server.address=0.0.0.0"]
