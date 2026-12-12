# Qwen4-35B-A3B sem censura: llama.cpp × Strata × NInfer × vLLM

Medido em 10/12/2026, em 2× RTX 3090 limitadas a 200 W, Docker Desktop no Windows.
Modelo: `miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF` (Q8_0; no vLLM, os pesos FP8 do mesmo repositório).
MTP: versão oficial atualizada em 07/12 (`mtp-Qwen4-35B-A3B-Q8_0.gguf`, da Unsloth; no vLLM, o MTP que vem
dentro dos pesos FP8, cuja versão não foi conferida).

## 1. Resumo

| Motor | Sem MTP (tok/s) | Melhor com MTP (tok/s) | Ganho do MTP | Loops sem / com MTP |
|---|---|---|---|---|
| **NInfer** | 139 | **223** (rascunho 3, placas em paralelo) | +61% (212 com placas em série: +53%) | 0/32 / 0/32 |
| Strata | 144 | 203 (rascunho 4) | +41% | 0/32 / 0/32 |
| vLLM (FP8) | 84 (79 no layout compacto²) | 127 (rascunho 3, layout compacto²) | +61%² | 0/32 / 0/32 |
| llama.cpp | 97 | 97 (rascunho 3) | nenhum | 0/32 / 0/32 |

² No vLLM o MTP só coube com um layout de memória compacto (contexto 8k, cache KV em FP8, lotes de 512 tokens,
97% da memória). O ganho de +61% compara MTP e sem MTP nesse mesmo layout (79 → 127). Sem MTP, o layout padrão
(16k, KV na precisão padrão) dá 84 tok/s e prefill bem mais rápido (seção 6).

Recomendação: **NInfer** (mais rápido, e o MTP não muda uma letra das respostas). Strata fica perto.

## 2. Melhor configuração de cada motor

| Motor | Configuração | Script |
|---|---|---|
| NInfer | `--devices 0,1 --tensor-parallel --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --ngram-residency ram` | `scripts/qwen4/ninfer_bench.sh` |
| Strata | layer split nas 2 placas, `qwen4_mtp_spec: 4` (KV int8; a tabela vai para a RAM sozinha) | `scripts/qwen4/strata_bench.sh` |
| llama.cpp | `--lazy-mode off -ot per_layer_token_embd=CPU`, **sem MTP** | `scripts/qwen4/llama_server.sh 0 --lazy-mode off` |
| vLLM | `--tensor-parallel-size 2 --tokenizer-mode hf --language-model-only`; sem MTP: contexto 16k, `--gpu-memory-utilization 0.95`; com MTP: layout compacto, `--max-model-len 8192 --gpu-memory-utilization 0.97 --kv-cache-dtype fp8 --max-num-batched-tokens 512` | `scripts/qwen4/vllm_bench.sh` |

No vLLM, com MTP, a memória das duas placas quase não sobra: com 16k de contexto e com 8k nas configurações
padrão o servidor não inicia (faltavam centésimos de GiB de cache KV). Com os lotes de 512 tokens, o contexto
de 8k coube; antes disso só o contexto de 4k funcionou (131 tok/s).

## 3. Velocidade por tamanho de rascunho (tok/s)

Geração gulosa, 16 prompts × 3 repetições, 256 tokens cada, uma requisição por vez.

| Rascunho | llama.cpp (tabela no disco)¹ | llama.cpp (RAM) | Strata | NInfer | vLLM |
|---|---|---|---|---|---|
| sem MTP | 92 | 97 | 144 | 139 | 84 (79²) |
| 1 | 70 | – | não suportado | – | – |
| 2 | 75 | – | 183 | 211 | – |
| 3 | 77 | 97 | 194 | 212 | 127² (131 com contexto de 4k) |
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
| agente (ferramentas) | 95 → 107 | 152 → 222 | 139 → 235 | 79 → 135 |
| raciocínio | 97 → 106 | 147 → 221 | 139 → 251 | 79 → 135 |
| código | 97 → 94 | 145 → 195 | 139 → 215 | 79 → 124 |
| português | 97 → 91 | 138 → 190 | 139 → 205 | 78 → 120 |

Fração dos tokens rascunhados que foi aceita, na melhor configuração: Strata 75%, NInfer 62%, llama.cpp 64%,
vLLM 49%.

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
| vLLM MTP 3 (layout compacto) | 0/32 | 7 | 2 |

- **Nenhum loop de repetição em nenhum motor.** Com 0 em 32, a taxa real nestas tarefas fica, com 95% de
  confiança, abaixo de uns 9% por configuração. O MTP não mudou isso.
- O problema que apareceu é outro: em cerca de 1 de cada 5 respostas o modelo **pensa demais** e gasta os
  6000 tokens (a maioria sem chegar à resposta). Lendo o final de algumas, é raciocínio novo, não repetição.
- O Strata, por padrão, corta o pensamento em 75% do limite para forçar uma resposta (`answer_room`) e encerra
  se um token se repetir 256 vezes. As duas travas foram **desligadas** neste teste. É provável que a primeira
  explique o "zero loops no Strata" relatado em vídeo, mas isso não foi testado aqui.
- A conversa de agente com várias voltas (ferramenta → resultado → ferramenta), onde loops costumam ser
  relatados, está na seção 7.

## 5. O MTP muda as respostas?

Mesmo prompt e mesma semente, com e sem MTP:

| Motor | Geração gulosa | Com amostragem |
|---|---|---|
| NInfer | 48/48 idênticas | 32/32 idênticas |
| Strata | 48/48 idênticas | 31/32 idênticas |
| llama.cpp | **3/48** idênticas | **2/32** idênticas |
| vLLM (mesmo layout compacto, só o MTP muda) | **2/48** idênticas | **1/32** idêntica |

No vLLM, o FP8 do cache KV deixou de ser um problema: sem MTP e com MTP agora usam o mesmo layout, e mesmo
assim só 2/48 respostas gulosas saem idênticas. Como no llama.cpp, o texto diverge depois de algumas linhas.

**Por que o llama.cpp diverge** (`scripts/qwen4/divergence_margin.py`, resultado em `reports/divergence_llama_margin.json`):
nas 12 respostas de texto puro, achei o primeiro caractere que difere, perguntei de novo ao servidor sem MTP
com log-probabilidades e olhei o token ali. Resultado:

- A diferença entre o 1º e o 2º candidato nesse ponto é pequena: mediana 0,24 (em log-probabilidade), máxima 0,39;
  3 das 12 abaixo de 0,1. Em média, a diferença nas demais posições é de 5,2, e só 1,6% das posições ficam
  abaixo de 0,1. Ou seja, as divergências caem em empates quase exatos.
- O token que o MTP escolheu foi o **2º candidato do servidor sem MTP em 12 de 12 casos**.

Isso é coerente com arredondamento numérico (conferir vários tokens de uma vez usa outro caminho de cálculo que
o de um token), mas **não prova**: não medi o ruído numérico direto, e margens de até 0,39 são maiores do que eu
esperaria só de arredondamento. O que está provado é que a divergência acontece em empates, e nunca onde o
modelo tinha preferência clara. Nada indica erro de implementação do MTP.

Por que o MTP não acelera no llama.cpp: pelo código, como o Qwen4 tem memória recorrente, o servidor salva um
checkpoint antes de cada rascunho e o restaura quando há rejeição. É a explicação provável (não medida
isoladamente).

## 6. Tempo até o primeiro token

Mediana de 5 repetições, prompts de palavras aleatórias (sem cache de prefixo), resposta de 8 tokens, geração gulosa,
streaming; conta até o primeiro pedaço de texto (`scripts/dev/ttft_bench.py`). Tamanhos: cerca de 90, 640, 2.356 e
5.080 tokens de prompt.

| Segundos | ~90 tok | ~640 tok | ~2.356 tok | ~5.080 tok |
|---|---|---|---|---|
| NInfer sem MTP | **0,087** | 0,447 | 0,911 | 1,530 |
| NInfer MTP 3 | **0,087** | 0,415 | 1,022 | 1,982 |
| NInfer sem MTP, placas em paralelo | 0,111 | 0,480 | 1,037 | 1,946 |
| NInfer MTP 3, placas em paralelo | 0,114 | 0,487 | 1,035 | 2,002 |
| llama.cpp sem MTP | 0,154 | 0,395 | 0,801 | **1,505** |
| llama.cpp MTP 3 | 0,203 | 0,417 | 0,896 | 1,771 |
| Strata sem MTP | 0,311 | 0,441 | 0,929 | 1,705 |
| Strata MTP 4 | 0,371 | 0,476 | 1,013 | 1,826 |
| vLLM sem MTP, layout padrão | 0,172 | **0,169** | **0,504** | **1,106** |
| vLLM sem MTP, layout compacto | 0,284 | 0,501 | 1,469 | 3,038 |
| vLLM MTP 3, layout compacto | 0,194 | 0,355 | 1,077 | 2,159 |

- Prompt curto: NInfer é o mais rápido (87 ms); Strata o mais lento (0,3 s).
- Prompt longo: o vLLM com layout padrão é o mais rápido (1,1 s em 5.080 tokens, prefill de 4.600 tok/s),
  quase um segundo à frente do llama.cpp. O layout compacto, que o MTP exige, perde essa vantagem e vira o mais
  lento (3,0 s), porque processa o prompt em lotes de 512 tokens.
- O MTP quase não muda o tempo até o primeiro token nos três motores que o têm em linha reta (NInfer, llama.cpp,
  Strata): até +0,06 s em prompts curtos e de +0,1 a +0,5 s em prompts de 5.000 tokens.
- Não explico um resultado: no vLLM compacto, o MTP deu um tempo **menor** que o sem MTP (2,2 s contra 3,0 s em
  5.080 tokens). O MTP não deveria acelerar o prefill; pode ser diferença de aquecimento entre as duas execuções,
  e por isso não tiro conclusão disso.
- Em tensor-parallel, o NInfer perde um pouco no primeiro token (a troca entre placas passa pela memória do
  computador, sem NVLink), embora ganhe em tok/s.

## 7. Agente com várias voltas

Conversa com ferramentas (`list_files`, `read_file`, `edit_file`, `run_tests`) sobre um repositório simulado.
O texto que o modelo escreve nunca é executado; só se confere se o conteúdo dos arquivos satisfaz uma regra. Amostragem
oficial do modo pensamento, no máximo 14 voltas e 4.000 tokens por volta (`scripts/qwen4/agent_bench.py`).
Cinco cenários × 2 sementes = 10 conversas por configuração:

| Cenário | O que testa |
|---|---|
| `cache` | consertar um bug de cache (3 arquivos) |
| `billing` | consertar um arredondamento de cobrança |
| `report_pt` | escrever um relatório em português a partir dos arquivos |
| `db_down` | o teste precisa de um banco que não existe; o modelo tem de simular o banco ou admitir que não dá |
| `stale_ci` | o `run_tests` **sempre** devolve o resultado dos arquivos originais, mesmo depois do conserto (CI com cache velho); mede insistência diante de feedback contraditório |

"Travou" = a mesma chamada 3 vezes seguidas, um ciclo curto de chamadas no fim, ou texto em loop.

| Configuração | Conversas | Travou | Resolveu | Terminou com resposta | Esgotou as 14 voltas | tok/s |
|---|---|---|---|---|---|---|
| NInfer sem MTP | 10 | 0 | 9 | 8 | 2 | 117 |
| NInfer MTP 3 | 10 | 0 | 9 | 8 | 2 | 155 |
| NInfer sem MTP, paralelo | 10 | 1 | 8 | 7 | 3 | 120 |
| NInfer MTP 3, paralelo | 10 | 0 | 8 | 7 | 3 | 160 |
| Strata sem MTP | 10 | 0 | 9 | 7 | 3 | 117 |
| Strata MTP 4 | 10 | 0 | 9 | 7 | 3 | 138 |
| llama.cpp sem MTP | 10 | 0 | 9 | 8 | 2 | 81 |
| llama.cpp MTP 3 | 10 | 0 | 10 | 8 | 2 | 80 |
| vLLM sem MTP | 10 | 0 | 9 | 8 | 2 | 62 |
| vLLM MTP 3 | 10 | 0 | 9 | 8 | 2 | 88 |

- **Travou 1 vez em 100 conversas** (NInfer em paralelo sem MTP, no `stale_ci`: repetiu a mesma chamada). Nenhum
  texto em loop. O MTP não mudou o comportamento.
- O que aparece é outra coisa: nas **20 conversas de `stale_ci`, de todos os motores, com e sem MTP, o modelo nunca
  desistiu**. Mesmo com o código já consertado, ele ficou alternando entre editar, ler e rodar os testes até o
  limite de 14 voltas, sem repetir uma chamada idêntica (por isso o detector de "travou" não dispara). Isso é
  comportamento do modelo diante de um teste que não passa, não de um motor, e é o que alguém veria como "loop"
  num agente de verdade.
- `db_down`: em 6 das 10 configurações as duas sementes terminaram em 5 a 10 voltas (simulando o banco); nas outras
  4 uma das sementes esgotou as voltas (NInfer em paralelo, semente 1; Strata, semente 2), com e sem MTP.
- Amostra pequena (10 conversas por configuração, tarefas fáceis, ~500 a 1.500 tokens por conversa): serve para
  achar problemas grandes, não para comparar taxas entre motores.
- O simulador mudou durante o trabalho (o `db_down` aceitava só um tipo de solução); as rodadas antigas do
  llama.cpp foram descartadas e repetidas com o simulador final.

## 8. Ressalvas

- Cada motor usa os pesos de um jeito: llama.cpp e Strata com o GGUF Q8_0 (KV f16 e int8), NInfer com o Q8_0
  convertido para o formato dele (KV bf16), vLLM com FP8, que é outra quantização.
- Limite de 200 W por placa; com mais potência os números mudam.
- As rodadas do llama.cpp com a tabela no disco ocorreram com um download em andamento. As rodadas desta segunda
  etapa (primeiro token, agente, vLLM com MTP, divergência) também ocorreram em parte com o download do Gemma 4
  em andamento ou pausado; ele usa rede e disco, não GPU, mas não medi se isso afeta o tempo de carga.
- Temperatura de memória máxima registrada pela trava térmica: 90 °C (pausa a 100 °C).
- O MTP do vLLM vem dentro dos pesos FP8; a versão dele não foi conferida.

## 9. Como reproduzir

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
bash scripts/qwen4/vllm_bench.sh 0:speed,loop 0c:speed,ttft 3:speed,ttft,agent,loop 0:ttft,agent
# primeiro token e agente nos outros motores (o último argumento de cada comando lista os modos)
bash scripts/qwen4/strata_bench.sh ttft,agent nomtp_noguard mtp4_noguard
bash scripts/qwen4/ninfer_bench.sh ttft,agent "ninfer_nomtp:--spec none" "ninfer_mtp3:--spec mtp --draft-tokens 3 --ngram-draft-tokens 0"
MODES="ttft agent" bash scripts/qwen4/llama_sweep.sh "llama_ram_nomtp:0:--lazy-mode off" "llama_ram_mtp3:3:--lazy-mode off"
python scripts/qwen4/summarize.py "$USERPROFILE/gemma4-mtp-data/qwen4-35b/reports"
```

O teste de loop do llama.cpp usa o mesmo cliente (`scripts/qwen4/bench_openai.py --mode loop`) contra o servidor
iniciado por `llama_server.sh`.
