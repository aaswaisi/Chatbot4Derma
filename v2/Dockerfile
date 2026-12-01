# Chatbot4Derma v2. Build from the repository root:
#   docker build -f v2/Dockerfile -t chatbot4derma:v2 .
# The paper version (./Dockerfile, image chatbot4derma:paper) is separate and untouched.

FROM python:3.14-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 ANONYMIZED_TELEMETRY=False \
    MODEL_DIR=/srv/model CHROMA_PATH=/srv/chroma OUT_DIR=/srv/out
RUN useradd --create-home --uid 10001 app
WORKDIR /srv
COPY v2/requirements.txt .
RUN pip install -r requirements.txt

# Build stage: download the embedding model and build the passage index.
FROM base AS build
COPY v2/requirements-build.txt .
RUN pip install -r requirements-build.txt
COPY v2/derma/__init__.py v2/derma/fetch_model.py derma/
RUN python -m derma.fetch_model /srv/model
COPY Dataset_Chatbot4Derma_Scraped_Articles.csv data/
ENV DATASET_PATH=/srv/data/Dataset_Chatbot4Derma_Scraped_Articles.csv
COPY v2/derma/config.py v2/derma/lang.py v2/derma/data.py v2/derma/chunking.py \
     v2/derma/embedder.py v2/derma/index.py v2/derma/build_index.py derma/
RUN python -m derma.build_index

# Runtime: the model, the index and the bot code. No dataset, no pandas, nothing downloaded at run time.
FROM base
COPY --from=build --chown=app:app /srv/model /srv/model
COPY --from=build --chown=app:app /srv/chroma /srv/chroma
RUN mkdir /srv/out && chown app:app /srv/out
COPY v2/derma/ derma/
USER app
CMD ["python", "-m", "derma.bot"]
