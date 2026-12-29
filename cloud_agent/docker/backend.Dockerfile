FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /workspace

COPY agent/requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip && pip install -r /tmp/requirements.txt \
    && pip install fastapi uvicorn pymysql requests langchain-openai langchain-neo4j langchain-milvus langchain-text-splitters

COPY agent ./agent
COPY app ./app
COPY mock_data ./mock_data

WORKDIR /workspace/app
EXPOSE 5000
CMD ["python", "app_main.py"]
