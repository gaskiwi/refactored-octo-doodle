FROM python:3.10-slim

WORKDIR /app

# Install system dependencies for all language compilation pipelines
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    clang \
    llvm \
    make \
    cython3 \
    python3-dev \
    nodejs \
    npm \
    wabt \
    && rm -rf /var/lib/apt/lists/*

# Install emscripten (optional -- JavaScript WASM path)
RUN git clone https://github.com/emscripten-core/emsdk.git /opt/emsdk \
    && cd /opt/emsdk \
    && ./emsdk install latest \
    && ./emsdk activate latest \
    || echo "emscripten installation skipped (non-critical)"

ENV PATH="/opt/emsdk:/opt/emsdk/upstream/emscripten:${PATH}"

# Copy requirements
COPY code_optimizer/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy application code
COPY code_optimizer/ /app/code_optimizer/

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PORT=8000

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')"

# Run the API server
CMD ["python", "-m", "uvicorn", "code_optimizer.inference.api_server:app", "--host", "0.0.0.0", "--port", "8000"]
