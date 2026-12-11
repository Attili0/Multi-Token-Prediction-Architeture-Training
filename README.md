# Gemma 4 12B — adaptação do MTP ao TrevorJS (Windows + Docker)

Adapta o assistant oficial `google/gemma-4-12B-it-assistant` (`Gemma4UnifiedAssistant`) ao alvo **congelado**
`TrevorJS/gemma-4-12B-it-uncensored`, para uso com o GGUF `Q8_0` no `llama.cpp`.
Especificação: `gemma4_mtp_training.md`. Regras de projeto: `CLAUDE.md`. Estado e evidências: `docs/gemma4/PROGRESS.md` (docs em `docs/<modelo>/`).

## Ambiente (somente Windows + Docker Desktop; sem WSL)

1. Docker Desktop com suporte a GPU. Opcional: defina `HF_TOKEN` no Windows (nunca em arquivo).
2. VS Code → *Reopen in Container*. O `initializeCommand` cria `%USERPROFILE%\gemma4-mtp-data` (fora do OneDrive),
   montado em `/data`; `GEMMA4_MTP_ROOT=/data/gemma4-12b` é definido automaticamente.
3. O `post-create.sh` roda `uv sync` (gera `uv.lock` na primeira vez — faça commit dele) e grava `reports/environment.json`.

Sem VS Code (equivalente), a partir da raiz do projeto, no PowerShell:

```powershell
docker build -t gemma4-mtp-dev -f .devcontainer/Dockerfile .devcontainer
docker run --rm -it --gpus all --ipc=host -v "${PWD}:/workspace" -v "$env:USERPROFILE\gemma4-mtp-data:/data" `
  -v gemma4-mtp-venv:/workspace/.venv -e GEMMA4_MTP_ROOT=/data/gemma4-12b -e UV_PROJECT_ENVIRONMENT=/workspace/.venv `
  -e HF_TOKEN -w /workspace gemma4-mtp-dev bash
```

## Fluxo (dentro do container)

```bash
uv run pytest -m "not gpu and not models and not llamacpp"        # testes com modelos minúsculos (CPU)
uv run python scripts/gemma4/env_report.py                               # versões, GPUs, teste BF16
uv run python scripts/gemma4/download_models.py                          # do zero, SHA256 verificado
uv run python scripts/gemma4/inspect_checkpoints.py                      # Fase A: architecture_audit.json
uv run pytest -m models                                           # tokenizer/arquitetura reais
bash scripts/gemma4/build_llama_cpp.sh                                   # llama.cpp CUDA sm_86
uv run python scripts/gemma4/download_datasets.py --config configs/smoke.yaml
uv run python scripts/gemma4/build_corpus.py --config configs/smoke.yaml --tag smoke --no-on-policy
uv run python scripts/gemma4/train_mtp.py --config configs/smoke.yaml --tag smoke
uv run python scripts/gemma4/evaluate_mtp.py --tag smoke --assistant original=$GEMMA4_MTP_ROOT/source/google-assistant-bf16 \
    --assistant adapted=$GEMMA4_MTP_ROOT/runs/smoke/best --hf-generate 8
uv run python scripts/gemma4/export_adapted.py --checkpoint $GEMMA4_MTP_ROOT/runs/smoke/best --gguf
uv run python scripts/gemma4/run_baseline.py --tag smoke --variant nomtp=none --variant adapted=<gguf>
```

Qualquer valor da configuração é sobrescrevível: `--config configs/pilot.yaml --set training.learning_rate=5e-6`.

## Decisões técnicas relevantes

* Pesos treináveis do assistant em **FP32** com *autocast* BF16 (parâmetros BF16 puros perdem atualizações com lr≈1e-5);
  export final em BF16.
* Features do professor calculadas *on the fly* (sem cache de KV em disco); KV cortado ao prefixo.
* Batches têm prefixo comum (sem padding), então nenhum KV/posição futura vaza para o assistant.
* Índices das camadas produtoras de KV são **descobertos** a partir de `layer_types` (e conferidos com `kv_sharing_modes`).
