FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    ANONYMIZED_TELEMETRY=False \
    DATASET_PATH=/srv/data/Dataset_Chatbot4Derma_Scraped_Articles.csv \
    CHROMA_PATH=/srv/chroma \
    OUT_DIR=/srv/out

RUN useradd --create-home --uid 10001 app
WORKDIR /srv

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY Dataset_Chatbot4Derma_Scraped_Articles.csv data/
COPY app/__init__.py app/kb.py app/build_index.py app/
RUN mkdir -p chroma out && chown -R app:app /srv
USER app

# Embed the whole dataset into ChromaDB once, here, so a container starts in
# seconds and needs no model download at runtime. Only the files above feed this
# step, so editing the bot does not trigger a re-embed.
RUN python -m app.build_index

COPY app/ app/

# The token is supplied at run time (-e TELEGRAM_TOKEN=... or --env-file .env).
CMD ["python", "-m", "app.bot"]
