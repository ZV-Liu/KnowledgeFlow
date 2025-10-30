FROM python:3.11-slim

# Install basic OS deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Environment: Gradio served to 0.0.0.0
ENV GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    PYTHONUNBUFFERED=1

# Expose Gradio default port
EXPOSE 7860

# Health check (optional)
HEALTHCHECK --interval=30s --timeout=5s --retries=5 CMD curl -fs http://localhost:7860/ || exit 1

# Entrypoint: run the Gradio app
CMD ["python", "frontend_app.py"]


