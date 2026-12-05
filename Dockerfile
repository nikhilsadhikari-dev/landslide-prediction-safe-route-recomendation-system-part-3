FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY landslide/ landslide/
# The trained model is not baked into the image; mount it at runtime:
#   docker run -p 8000:8000 -v /path/to/artifacts:/app/artifacts landslide-safe-route
ENV LANDSLIDE_ARTIFACTS=/app/artifacts
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "landslide.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
