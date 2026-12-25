# NVIDIA GPU support included. Models and projects stay outside the image:
# see docker-compose.yml.
# The exact base image is named so that unchanged layers stay the same between releases, and an
# update downloads only what changed.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# The CUDA libraries come with these wheels. cu126 still supports GTX 10 and 16 cards.
RUN pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1 torchvision==0.29.1

COPY requirements.txt /tmp/
RUN pip install -r /tmp/requirements.txt

# SAM 2 at the exact version the results were checked with. Its optional CUDA extension needs
# a compiler and only fills small holes, which "Fill gaps" does here.
ARG SAM2=2b90b9f5ceec907a1c18123530e92e794ad901a4
RUN SAM2_BUILD_CUDA=0 pip install --no-build-isolation --no-deps \
    "https://github.com/facebookresearch/sam2/archive/${SAM2}.tar.gz"

RUN useradd --create-home studio && mkdir -p /data /checkpoints && chown studio /data
WORKDIR /app
COPY engine engine
COPY server server
COPY tests tests

ENV STUDIO_BIND=0.0.0.0 STUDIO_PORT=8420 STUDIO_DATA=/data STUDIO_CHECKPOINTS=/checkpoints
USER studio
VOLUME /data
EXPOSE 8420
HEALTHCHECK --interval=30s --start-period=20s CMD \
    python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8420/api/models', timeout=5)"
CMD ["python", "-W", "ignore", "-m", "server"]
