FROM python:3.11-slim

WORKDIR /app

# Install deps first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only runtime files (not training cache/floorsheets — .dockerignore handles that)
COPY *.py ./
COPY static/ static/
COPY models/ models/
COPY data/ data/

# Create logs dir
RUN mkdir -p logs

EXPOSE 8766

CMD ["python", "run_api.py"]
