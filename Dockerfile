FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    DOMINO_MODEL_PATH=/app/models/ppo_256_champion

WORKDIR /app

COPY requirements-web.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements-web.txt

COPY domino/ /app/domino/
COPY web/ /app/web/
COPY models/ppo_256_champion.pt models/ppo_256_champion.json /app/models/

EXPOSE 7860

CMD ["sh", "-c", "uvicorn web.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
