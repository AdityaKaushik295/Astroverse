# Single-container deployment (e.g. Hugging Face Spaces, port 7860). UNTESTED here: build and try locally first.
FROM node:22-slim AS web
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-torch.txt ./
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY astroverse ./astroverse
COPY models ./models
COPY data/processed ./data/processed
COPY data/samples ./data/samples
COPY --from=web /app/frontend/dist ./frontend/dist
EXPOSE 7860
CMD ["uvicorn", "astroverse.api.app:app", "--host", "0.0.0.0", "--port", "7860"]
