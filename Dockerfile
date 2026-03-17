# Use a slim Python 3.12 image as the base
FROM python:3.12-slim

# Stop Python from buffering stdout/stderr (prevents missing Fly.io logs!)
ENV PYTHONUNBUFFERED=1

# Install uv for fast dependency management
RUN pip install uv

# Set the working directory
WORKDIR /app

# Copy dependency files first
COPY pyproject.toml uv.lock ./

# Install dependencies (frozen to ensure lockfile exactness, no-dev to skip pytest etc)
# This creates the virtualenv at /app/.venv
RUN uv sync --frozen --no-dev

# Copy the application source code and static files
COPY src/ ./src/

# Expose the default Fly.io port
EXPOSE 8080

# Run the FastAPI application using uvicorn directly from the virtual environment
CMD ["/app/.venv/bin/uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers"]
