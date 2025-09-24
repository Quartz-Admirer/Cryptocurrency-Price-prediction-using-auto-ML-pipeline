FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_PROCESS_URL=http://data_process:8001/data

WORKDIR /app

COPY ./inference/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY .. /app/microservices

VOLUME ["/app/microservices/artifacts"]

EXPOSE 8003

CMD ["uvicorn", "microservices.inference.app:app", "--host", "0.0.0.0", "--port", "8003"]


