# Train first (python -m src.train) so ./artifacts is populated, then:
#   docker build -t fraud-detection . && docker run -p 8000:8000 fraud-detection
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv

COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt

COPY app ./app
COPY src ./src
COPY artifacts ./artifacts

RUN useradd --no-create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
