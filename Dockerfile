FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md requirements.txt ./
COPY src ./src
COPY configs ./configs
COPY data/toy_abstracts.csv ./data/toy_abstracts.csv
COPY docs ./docs
COPY scripts ./scripts

RUN python -m pip install --upgrade pip && python -m pip install -e .

CMD ["qsvc", "train", "--config", "configs/toy.yaml"]
