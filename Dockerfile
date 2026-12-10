FROM python:3.12-slim AS base
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app PIP_NO_CACHE_DIR=1
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY src src
COPY app app
COPY configs configs
COPY .streamlit .streamlit
RUN useradd --create-home --uid 10001 sentiment

FROM base AS demo
USER sentiment
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app/demo.py", "--server.address=0.0.0.0", "--server.headless=true"]

FROM base AS api
COPY requirements-transformer.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 \
    && pip install -r requirements-transformer.txt
RUN mkdir /app/models && chown sentiment:sentiment /app/models
USER sentiment
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
