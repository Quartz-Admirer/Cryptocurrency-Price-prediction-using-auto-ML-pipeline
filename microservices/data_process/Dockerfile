FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY ./data_process/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY .. /app/microservices

EXPOSE 8001

CMD ["uvicorn", "microservices.data_process.app:app", "--host", "0.0.0.0", "--port", "8001"]


