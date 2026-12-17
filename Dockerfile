FROM python:3.12.10-slim-bookworm

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY nimbusdesk nimbusdesk
COPY data data
COPY tools tools
COPY tests tests

ENV PYTHONUNBUFFERED=1
RUN mkdir -p /var/cache/nimbusdesk && chown 65534 /var/cache/nimbusdesk
USER 65534
