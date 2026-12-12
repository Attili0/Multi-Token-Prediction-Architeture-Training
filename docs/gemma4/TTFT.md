# Gemma 4 12B (TrevorJS): tempo até o primeiro token

Medido em 11/12/2026, em 2× RTX 3090 limitadas a 200 W, Docker Desktop no Windows. Mesmo cliente e mesmo protocolo
usados no Qwen4 (`scripts/dev/ttft_bench.py`): prompts de palavras aleatórias (sem cache de prefixo), 5 repetições,
resposta de 8 tokens, geração gulosa, streaming; conta até o primeiro pedaço de texto. Script:
`scripts/gemma4/ttft_bench.sh`. Respostas e medidas em `%USERPROFILE%\gemma4-mtp-data\gemma4-12b\reports\ttft_gemma_*.json`.

Os tamanhos de prompt em tokens variam um pouco por motor (mesmas palavras, tokenizadores e modelos de chat
diferentes): cerca de 80, 577, 2.114 e 4.565 tokens no llama.cpp; 77, 576, 2.111 e 4.562 no vLLM.

## Resultado (mediana, segundos)

| Motor e configuração | ~80 tok | ~577 tok | ~2.114 tok | ~4.565 tok |
|---|---|---|---|---|
| llama.cpp Q8_0, sem MTP | 0,167 | 0,517 | 1,354 | 2,068 |
| llama.cpp Q8_0, MTP original (Unsloth), rascunho 8 | 0,170 | 0,538 | 1,375 | 2,147 |
| llama.cpp Q8_0, MTP H9, rascunho 8 | 0,207 | 0,544 | 1,529 | 2,109 |
| vLLM BF16, sem MTP | 0,214 | 0,347 | 0,993 | 2,037 |
| vLLM BF16, MTP H9, rascunho 4 | 0,215 | 0,366 | 1,020 | 2,066 |

## O que isso mostra

- **O MTP quase não muda o tempo até o primeiro token**, nem o original nem o H9: no vLLM a diferença é de 0,001
  a 0,03 s; no llama.cpp, até 0,08 s (em prompt longo, 2,07 → 2,15 s). A exceção é o H9 no llama.cpp com prompt de
  80 tokens (0,17 → 0,21 s) e de 2.114 tokens (1,35 → 1,53 s); com 5 repetições e sem medir a variação, não dá para
  dizer se isso é efeito do H9 ou ruído.
- No prompt curto o llama.cpp responde antes (0,17 s contra 0,21 s no vLLM); do prompt de 577 tokens em diante o
  vLLM é mais rápido (0,35 contra 0,52 s, e 0,99 contra 1,35 s), e em 4.565 tokens os dois empatam em torno de 2 s.
- Isso difere do que o relatório principal registrou no vLLM (seção 6.5 de [`RELATORIO.md`](RELATORIO.md): o MTP
  atrasava o primeiro token em cerca de 0,1 s). Lá a medição foi outra: 100 prompts reais por conjunto e
  configuração de servidor diferente; aqui são prompts sintéticos de tamanho controlado, com `--enforce-eager`,
  `--max-num-seqs 1` e 85% da memória. Os números não são comparáveis entre si.

## Condições

- llama.cpp: build 13112 do projeto, `-ngl 999 -fa on -c 8192 --parallel 1 --cache-ram 0 --jinja`, Q8_0 do
  TrevorJS; MTP com `--spec-type draft-mtp --spec-draft-n-max 8`. Memória nas duas placas: cerca de 7 GB cada.
- vLLM: imagem fixada por digest (a mesma do Qwen4), pesos BF16 do TrevorJS, `--tensor-parallel-size 2
  --max-model-len 8192 --max-num-seqs 1 --language-model-only --gpu-memory-utilization 0.85 --enforce-eager`;
  MTP H9 com `num_speculative_tokens 4` (melhor valor no vLLM, segundo o relatório principal). Memória: cerca de
  20 GB por placa. O servidor com o MTP original no vLLM não foi medido aqui (o relatório principal tem a
  comparação de velocidade).
- Strata e NInfer não foram testados com o Gemma 4: não verifiquei se eles suportam esse modelo.
- Os pesos foram baixados de novo do Hugging Face nesta rodada (revisões fixadas em
  `datasets/manifests/model_revisions.json`). O download ocorreu em parte durante as medições de vLLM do Qwen4,
  mas não durante estas do Gemma 4.
- Esta tabela mostra só a mediana; não analisei a variação entre as 5 repetições, então diferenças abaixo de uns
  0,05 s não devem ser interpretadas.

## Como reproduzir

```bash
docker network create qwen-bench   # se ainda não existir
bash scripts/gemma4/ttft_bench.sh llama
bash scripts/gemma4/ttft_bench.sh vllm
```
