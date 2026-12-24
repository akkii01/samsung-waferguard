FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml ./
COPY waferguard ./waferguard
COPY configs ./configs
COPY data/sop ./data/sop
RUN pip install --no-cache-dir -e .
EXPOSE 8000
CMD ["uvicorn", "waferguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]