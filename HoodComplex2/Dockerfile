FROM python:3.13-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir fastapi uvicorn pydantic-settings

# Copy application code
COPY src/ ./src/
COPY config/ ./config/

# Create data and models directories
RUN mkdir -p /app/data/raw /app/data/monitoring /app/data/drift /app/models

# Expose API port
EXPOSE 8000

# Default command: run the trade suggestion API
CMD ["python", "-m", "uvicorn", "src.api.trade_suggestion:app", "--host", "0.0.0.0", "--port", "8000"]
