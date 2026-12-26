# Page of MSAF (msaf ui) for anybody, with some example songs. See README.md
FROM python:3.12-slim

# What to install: a version ("msaf==1.0.0") or the URL of its code
ARG MSAF=https://github.com/urinieto/msaf/archive/refs/heads/main.tar.gz

# The compiled code of numba is saved in the image, so it has to work on any processor
ENV PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/demo/numba \
    NUMBA_CPU_NAME=generic \
    MPLCONFIGDIR=/tmp/matplotlib \
    MSAF_FLAGS=weights_dir=/demo/weights

RUN useradd --create-home demo && mkdir /demo && chown demo /demo
RUN pip install --no-cache-dir "$MSAF"

USER demo
WORKDIR /demo
COPY prepare.py .
# Downloads the songs and the weights, and computes the features of the songs
RUN python prepare.py

# Cloud Run sets the port
ENV PORT=8080
CMD exec msaf ui --public --port "$PORT" --cache-dir features \
    --about https://github.com/urinieto/msaf/tree/main/demo songs
