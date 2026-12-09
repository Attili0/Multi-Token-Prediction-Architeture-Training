#!/bin/bash
# usage: dr_bg.sh <container-name> "<cmd>"   (detached, named container, mounts as dr.sh)
cd "C:/Users/rafae/OneDrive/Área de Trabalho/projetos/projetos em código/treinamento de MTP do gemma 4/Multi-Token-Prediction-Architeture-Training"
MSYS_NO_PATHCONV=1 docker run -d --name "$1" --gpus=all --shm-size=32g --ipc=host -v "C:\Users\rafae\gemma4-mtp-data:/data" -v "$(pwd -W):/workspace" -v gemma4-mtp-venv:/workspace/.venv -v gemma4-mtp-hf-cache:/root/.cache/huggingface -e GEMMA4_MTP_ROOT=/data/gemma4-12b -e SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt -w /workspace gemma4-mtp-dev bash -lc "$2"
