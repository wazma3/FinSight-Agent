FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt && pip check
ARG WITH_BGE=0
RUN if [ "$WITH_BGE" = "1" ]; then \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 && \
    pip install --no-cache-dir sentence-transformers==3.4.1 transformers==4.48.3 && pip check; \
    fi
COPY agent.py ingest.py ./
COPY research/ ./research/
USER 10001:10001
CMD ["python", "-m", "uvicorn", "research.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]
