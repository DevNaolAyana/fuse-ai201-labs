FROM python:3.13-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install OpenMP runtime required by XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install minimal CPU-only API runtime dependencies
RUN pip install --no-cache-dir --default-timeout=120 \
    fastapi \
    uvicorn \
    pydantic \
    pydantic-settings==2.16.2 \
    joblib \
    numpy \
    pandas \
    scikit-learn==1.9.0 \
    xgboost-cpu==3.4.1

# Copy application source code and models
COPY api/ ./api/
COPY models/ ./models/

# Expose port for FastAPI application
EXPOSE 8000

# Run FastAPI app with Uvicorn
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
