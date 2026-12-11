# Qwen4-35B-A3B (sem censura) — testes de MTP

Resultados: [`RESULTADOS.md`](RESULTADOS.md).

## Onde fica cada coisa

| O quê | Onde |
|---|---|
| Documentação e relatório | `docs/qwen4/` |
| Scripts (download, preparação, benchmarks) | `scripts/qwen4/` |
| Configs do Strata | `scripts/qwen4/strata-configs/` |
| Testes | `tests/qwen4/` |
| Modelos, conversões, respostas (JSON) e logs | `%USERPROFILE%\gemma4-mtp-data\qwen4-35b\` (fora do Git) |

## Origem dos arquivos

| Arquivo | Fonte | Versão |
|---|---|---|
| Alvo Q8_0 GGUF | `miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF` | sha256 em `download_gguf.sh` |
| MTP Q8_0 GGUF | `unsloth/Qwen4-35B-A3B-GGUF`, pasta `MTP/` | sha256 em `download_gguf.sh` |
| Pesos FP8 (vLLM) | `miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF` | revisão `4fb6b3f5…`; sha256 em `fp8_files.txt` |
| Config e tokenizador | `Qwen/Qwen4-35B-A3B` | revisão `c93e56b88723044caa5fb44d752795e41f7a0cc8` |
| Conversor do NInfer | `github.com/iamwavecut/ninfer-all` | commit `7289f10a1a67c293519a65fc335bbf949c48c801` |

## Preparação (PowerShell, na raiz do repositório)

Ainda sem script (foram feitos à mão): baixar `hf-config\` (config e tokenizador), os arquivos JSON que
acompanham os pesos em `fp8\` e clonar o conversor em `ninfer-src\`.

Os scripts rodam dentro de contêineres e esperam que a pasta de dados do Qwen4 esteja montada. Copie-os
para lá antes:

```powershell
$q = "$env:USERPROFILE\gemma4-mtp-data\qwen4-35b"
```

```powershell
Copy-Item scripts\qwen4\download_gguf.sh, scripts\qwen4\download_fp8.sh, scripts\qwen4\fp8_files.txt, scripts\qwen4\ninfer_convert.sh, scripts\qwen4\strata_prep.sh $q
```

GGUFs (alvo e MTP); as pastas `models` e `fp8` precisam existir:

```powershell
docker run --rm -v "$env:USERPROFILE\gemma4-mtp-data:/data" -e SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt gemma4-mtp-dev bash /data/qwen4-35b/download_gguf.sh
```

Pesos FP8 (cerca de 60 GB):

```powershell
docker run --rm -v "${q}:/q" -e SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt gemma4-mtp-dev bash /q/download_fp8.sh
```

Conversão para o NInfer (precisa do código do conversor em `ninfer-src` e da config em `hf-config`):

```powershell
docker run --rm -e PYTHONDONTWRITEBYTECODE=1 -v "${q}:/q" -v gemma4-mtp-venv:/workspace/.venv:ro gemma4-mtp-dev bash /q/ninfer_convert.sh
```

Preparação para o Strata:

```powershell
docker run --rm --network none -v "$q\models:/models:ro" -v "$q\strata:/prep" -v "$q\strata_prep.sh:/strata_prep.sh:ro" --entrypoint sh ghcr.io/niko1221/strata@sha256:a6a07436053436eda13ee8b6905b149ba6e466eb68a8a3180ee4f3238198cb8e /strata_prep.sh
```

```powershell
Copy-Item scripts\qwen4\strata-configs\*.json $q\strata
```

Os comandos dos benchmarks estão na seção 7 do relatório.

## Testar outro MTP

Coloque o arquivo novo em `qwen4-35b\models\` com um nome próprio e dê um rótulo próprio às rodadas, para os
relatórios JSON não se sobrescreverem. Hoje o nome do arquivo MTP está fixo em `llama_server.sh`,
`ninfer_convert.sh` e `strata_prep.sh`; no vLLM o MTP vem dentro dos pesos FP8.
