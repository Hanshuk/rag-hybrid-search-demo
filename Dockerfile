FROM python:3.12-slim
WORKDIR /app
COPY src ./src
COPY data ./data
ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["python", "-m", "rag_hybrid.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
