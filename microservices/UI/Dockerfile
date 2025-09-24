FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TRAIN_URL=http://train:8002 \
    INFER_URL=http://inference:8003

WORKDIR /app

COPY ./UI/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY .. /app/microservices

EXPOSE 8004

CMD ["uvicorn", "microservices.UI.app:app", "--host", "0.0.0.0", "--port", "8004"]


