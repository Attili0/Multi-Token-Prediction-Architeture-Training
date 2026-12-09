# Gemma 4 MTP training environment.
# Lightweight Ubuntu LTS base. Python is installed once in the image;
# project dependencies live in the project .venv (a Docker named volume).
#
# CUDA notes:
#  - PyTorch wheels ship their own CUDA runtime (cu132); the image does not need
#    the toolkit for training.
#  - llama.cpp (GGUF conversion / speculative-decoding benchmarks) is compiled
#    with GGML_CUDA=ON and needs nvcc + cuBLAS headers. We install only the
#    minimal build toolchain, matching the host driver (CUDA UMD 13.3).
#  - The NVIDIA driver itself is injected by the container runtime (--gpus=all).
FROM ubuntu:24.04

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /usr/local/bin/

ARG CUDA_MAJOR_MINOR=13-3

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=America/Sao_Paulo \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_CACHE_DIR=/tmp/uv-cache \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Native libraries and tools only. Python packages are installed into .venv later.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        git-lfs \
        openssh-client \
        sudo \
        build-essential \
        pkg-config \
        cmake \
        ninja-build \
        ccache \
        libcurl4-openssl-dev \
        libssl-dev \
        ffmpeg \
        libgl1 \
        libglib2.0-0t64 \
        libgomp1 \
        libsm6 \
        libxext6 \
        libxrender1 \
        jq \
        unzip \
        ripgrep \
        fd-find \
        procps \
        iproute2 \
        dnsutils \
        time \
    && git lfs install --system \
    && rm -rf /var/lib/apt/lists/*

# Minimal CUDA build toolchain for llama.cpp (nvcc, cudart, CCCL, cuBLAS).
RUN curl -fsSL -o /tmp/cuda-keyring.deb \
        https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
    && dpkg -i /tmp/cuda-keyring.deb && rm /tmp/cuda-keyring.deb \
    && apt-get update && apt-get install -y --no-install-recommends \
        cuda-minimal-build-${CUDA_MAJOR_MINOR} \
        libcublas-dev-${CUDA_MAJOR_MINOR} \
        cuda-nvml-dev-${CUDA_MAJOR_MINOR} \
    && rm -rf /var/lib/apt/lists/*

ENV CUDA_HOME=/usr/local/cuda \
    PATH="/usr/local/cuda/bin:/usr/local/bin:${PATH}"

# Pin the interpreter used to create the project's virtual environment.
RUN uv python install 3.13.18 \
    && PYTHON_BIN="$(uv python find --managed-python 3.13.18)" \
    && ln -sfn "${PYTHON_BIN}" /usr/local/bin/python \
    && ln -sfn "${PYTHON_BIN}" /usr/local/bin/python3 \
    && ln -sfn "${PYTHON_BIN}" /usr/local/bin/python3.13 \
    && /usr/local/bin/python --version \
    && nvcc --version \
    && rm -rf /root/.cache/uv
