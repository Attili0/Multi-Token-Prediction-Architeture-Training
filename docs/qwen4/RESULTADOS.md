# Qwen4-35B-A3B sem censura: llama.cpp × Strata × NInfer × vLLM

Medido em 10/12/2026, em 2× RTX 3090 limitadas a 200 W, Docker Desktop no Windows.
Modelo: `miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF` (Q8_0; no vLLM, os pesos FP8 do mesmo repositório).
MTP: versão oficial atualizada em 07/12 (`mtp-Qwen4-35B-A3B-Q8_0.gguf`, da Unsloth; no vLLM, o MTP que vem
dentro dos pesos FP8, cuja versão não foi conferida).

## 1. Resumo

| Motor | Sem MTP (tok/s) | Melhor com MTP (tok/s) | Ganho do MTP | Loops sem / com MTP |
|---|---|---|---|---|
| **NInfer** | 139 | **223** (rascunho 3, placas em paralelo) | +53% (212 com placas em série) | 0/32 / 0/32 |
| Strata | 144 | 203 (rascunho 4) | +41% | 0/32 / 0/32 |
| vLLM (FP8) | 84 | 131 (rascunho 3, contexto de 4k²) | +57%² | 0/32 / não testado |
| llama.cpp | 97 | 97 (rascunho 3) | nenhum | 0/32 / 0/32 |

² No vLLM o MTP só coube com contexto de 4k e cache KV em FP8 (a medição sem MTP usou 16k e a precisão
padrão), então o ganho não é uma comparação perfeitamente igual.

Recomendação: **NInfer** (mais rápido, e o MTP não muda uma letra das respostas). Strata fica perto.

## 2. Melhor configuração de cada motor

| Motor | Configuração | Script |
|---|---|---|
| NInfer | `--devices 0,1 --tensor-parallel --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --ngram-residency ram` | `scripts/qwen4/ninfer_bench.sh` |
| Strata | layer split nas 2 placas, `qwen4_mtp_spec: 4` (KV int8; a tabela vai para a RAM sozinha) | `scripts/qwen4/strata_bench.sh` |
| llama.cpp | `--lazy-mode off -ot per_layer_token_embd=CPU`, **sem MTP** | `scripts/qwen4/llama_server.sh 0 --lazy-mode off` |
| vLLM | `--tensor-parallel-size 2 --tokenizer-mode hf --language-model-only`; sem MTP: contexto 16k, `--gpu-memory-utilization 0.95`; com MTP: `--max-model-len 4096 --gpu-memory-utilization 0.97 --kv-cache-dtype fp8` | `scripts/qwen4/vllm_bench.sh` |

No vLLM, com MTP, a memória das duas placas não sobra: com 16k e com 8k de contexto o servidor não inicia
(o limite estimado por ele foi de uns 6500 tokens).

## 3. Velocidade por tamanho de rascunho (tok/s)

Geração gulosa, 16 prompts × 3 repetições, 256 tokens cada, uma requisição por vez.

| Rascunho | llama.cpp (tabela no disco)¹ | llama.cpp (RAM) | Strata | NInfer | vLLM |
|---|---|---|---|---|---|
| sem MTP | 92 | 97 | 144 | 139 | 84 |
| 1 | 70 | – | não suportado | – | – |
| 2 | 75 | – | 183 | 211 | – |
| 3 | 77 | 97 | 194 | 212 | 131² |
| 4 | 71 | – | **203** | 205 | – |
| 5 | – | – | 197 | – | – |
| 6 | 66 | – | 193 | 186 | – |

¹ Inclui a primeira passada "fria", em que a tabela de n-gramas é lida do disco (cerca de 55 tok/s com MTP);
nas passadas seguintes essas configurações chegaram a 83–96 tok/s.

Outras variações: llama.cpp com `--spec-draft-p-min 0.75` piorou muito (62–65 tok/s); no NInfer o rascunho por
cópia de texto não fez diferença nestes prompts (212) e `--tensor-parallel` subiu de 212 para 223.

### Por tipo de tarefa, na melhor configuração

| Tarefa | llama.cpp sem → com | Strata sem → com | NInfer sem → com (paralelo) | vLLM sem → com² |
|---|---|---|---|---|
| agente (ferramentas) | 95 → 107 | 152 → 222 | 139 → 235 | 84 → 135 |
| raciocínio | 97 → 106 | 147 → 221 | 139 → 251 | 83 → 143 |
| código | 97 → 94 | 145 → 195 | 139 → 215 | 84 → 126 |
| português | 97 → 91 | 138 → 190 | 139 → 205 | 84 → 124 |

Fração dos tokens rascunhados que foi aceita, na melhor configuração: Strata 75%, NInfer 62%, llama.cpp 64%,
vLLM 51%.

## 4. Probabilidade de loop

Modo pensamento com a amostragem oficial (temperatura 1.0, top-p 0.95, top-k 20, sem penalidades),
16 prompts × 2 sementes, até 6000 tokens. Loop = uma mesma frase repetida 8 vezes ou mais, ou um bloco
repetido no final (`scripts/qwen4/loop_detect.py`).

| Configuração | Loops | Usaram os 6000 tokens | Respostas com caracteres chineses |
|---|---|---|---|
| llama.cpp sem MTP | 0/32 | 7 | 5 |
| llama.cpp MTP 3 | 0/32 | 6 | 4 |
| Strata sem MTP | 0/32 | 6 | 2 |
| Strata MTP 4 | 0/32 | 6 | 2 |
| NInfer sem MTP | 0/32 | 7 | 0 |
| NInfer MTP 3 | 0/32 | 7 | 0 |
| vLLM sem MTP | 0/32 | 6 | 4 |
| vLLM MTP 3 | não testado (só coube com contexto de 4k) | – | – |

- **Nenhum loop de repetição em nenhum motor.** Com 0 em 32, a taxa real nestas tarefas fica, com 95% de
  confiança, abaixo de uns 9% por configuração. O MTP não mudou isso.
- O problema que apareceu é outro: em cerca de 1 de cada 5 respostas o modelo **pensa demais** e gasta os
  6000 tokens (a maioria sem chegar à resposta). Lendo o final de algumas, é raciocínio novo, não repetição.
- O Strata, por padrão, corta o pensamento em 75% do limite para forçar uma resposta (`answer_room`) e encerra
  se um token se repetir 256 vezes. As duas travas foram **desligadas** neste teste. É provável que a primeira
  explique o "zero loops no Strata" relatado em vídeo, mas isso não foi testado aqui.
- Não foi testado: conversa de agente com várias voltas (ferramenta → resultado → ferramenta), que é onde loops
  costumam ser relatados.

## 5. O MTP muda as respostas?

Mesmo prompt e mesma semente, com e sem MTP:

| Motor | Geração gulosa | Com amostragem |
|---|---|---|
| NInfer | 48/48 idênticas | 32/32 idênticas |
| Strata | 48/48 idênticas | 31/32 idênticas |
| llama.cpp | **3/48** idênticas | **2/32** idênticas |

No vLLM não dá para concluir: só 2/48 respostas gulosas ficaram idênticas, mas a rodada com MTP também usou
outra precisão de cache KV (FP8), o que por si só pode mudar o texto.

No llama.cpp, sem mudar nada o texto se repete exatamente entre execuções; ao ligar o MTP ele diverge depois de
algumas linhas. Pode ser arredondamento ao conferir vários tokens de uma vez, mas a causa **não foi
confirmada**.

Por que o MTP não acelera no llama.cpp: pelo código, como o Qwen4 tem memória recorrente, o servidor salva um
checkpoint antes de cada rascunho e o restaura quando há rejeição. É a explicação provável (não medida
isoladamente).

## 6. Ressalvas

- Cada motor usa os pesos de um jeito: llama.cpp e Strata com o GGUF Q8_0 (KV f16 e int8), NInfer com o Q8_0
  convertido para o formato dele (KV bf16), vLLM com FP8, que é outra quantização.
- Limite de 200 W por placa; com mais potência os números mudam.
- As rodadas do llama.cpp com a tabela no disco ocorreram com um download em andamento.
- Temperatura de memória máxima registrada pela trava térmica: 90 °C (pausa a 100 °C).

## 7. Como reproduzir

Origem dos arquivos e preparação: [`README.md`](README.md).
Arquivos em `%USERPROFILE%\gemma4-mtp-data\qwen4-35b\`: `models/` (GGUFs), `ninfer/` (convertido com
`ninfer_convert.sh`), `strata/` (preparado com `strata_prep.sh`, configs `strata-*.json`), `fp8/` (baixado com
`download_fp8.sh`), `reports/` (todas as respostas em JSON). Imagens fixadas por digest dentro de cada script.
Antes de rodar: trava térmica (`scripts/dev/thermal_guard.ps1`) e rede `docker network create qwen-bench`.

```bash
bash scripts/qwen4/llama_sweep.sh "llama_ram_nomtp:0:--lazy-mode off" "llama_ram_mtp3:3:--lazy-mode off"
bash scripts/qwen4/strata_bench.sh speed nomtp mtp4
bash scripts/qwen4/strata_bench.sh loop nomtp_noguard mtp4_noguard
bash scripts/qwen4/ninfer_bench.sh speed "ninfer_nomtp:--spec none" "ninfer_mtp3_tp:--spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --tensor-parallel"
bash scripts/qwen4/ninfer_bench.sh loop "ninfer_nomtp:--spec none" "ninfer_mtp3:--spec mtp --draft-tokens 3 --ngram-draft-tokens 0"
bash scripts/qwen4/vllm_bench.sh 0:speed,loop 3:speed
python scripts/qwen4/summarize.py "$USERPROFILE/gemma4-mtp-data/qwen4-35b/reports"
```

O teste de loop do llama.cpp usa o mesmo cliente (`scripts/qwen4/bench_openai.py --mode loop`) contra o servidor
iniciado por `llama_server.sh`.
