FROM python:3.12-slim

RUN useradd --create-home --uid 1000 adm
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY lab/ lab/
COPY results/ results/
RUN mkdir -p data/processed && chown -R adm:adm /app

USER adm
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "src.api_server:app", "--host", "0.0.0.0", "--port", "8000"]
