# Gemma 4 12B MTP — registro de experimentos (formato de artigo, log vivo)

Alvo congelado: `TrevorJS/gemma-4-12B-it-uncensored` (Q8_0 em llama.cpp). Treinável: `google/gemma-4-12B-it-assistant`
(`Gemma4UnifiedAssistant`, 4 camadas, hidden 1024, projeções 7680→1024 e 1024→3840, KV compartilhado do alvo).
Revisões, hashes e build do llama.cpp: `reports/environment.json`, `PROGRESS.md`. Todos os números abaixo foram medidos;
o que está pendente está marcado como **PENDENTE**.

Condições de hardware: 2×RTX 3090, TDP 200 W (definido pelo usuário), guarda térmica ativa (`RESUME.md`). Os tok/s
absolutos mudam entre rodadas (clock/temperatura/GPU usada); **só aceitação e razões medidas na mesma rodada e na mesma GPU
são comparáveis**.

## 1. Métricas

* **Teacher-forced (val)**: `kl[h]`, `top1[h]` (argmax do assistant == argmax do alvo), `accepted_len` (cumprod dos acertos
  top-1, é a previsão do número de tokens aceitos por ciclo com verificação gulosa). Treino e validação usam o rollout recursivo
  real (feedback = hidden projetado do próprio assistant).
* **Ponta a ponta (llama.cpp)**: aceitação = tokens de rascunho aceitos / propostos, tok/s, razão contra o Q8_0 sem MTP,
  bootstrap pareado por prompt (`analyze_e2e.py`).
* Referência original no val on-policy (149 sequências): top1 = 0.810/0.770/0.758/0.735, accepted_len 2.411, KL 0.894/1.089/1.212/1.381.
* Referência original em llama.cpp, 100 prompts limpos (`e2e_baselines_A.json`): aceitação 0.5334, speedup 2.045×.

## 2. Pilot 1 (resultado negativo, com defeito de dados)
Corpus sem dados de chat/código por bug de tokenização (corrigido). KL caiu muito, aceitação em llama.cpp = paridade/pior que o
original (30 prompts: ver `PROGRESS.md`). Conclusão: o resultado não vale como teste de hipótese; serviu para achar o bug.

## 3. Pilot 2 — corpus on-policy (gerado pelo próprio Q8_0 em greedy, 4173 ex., 2.24 M tokens, 1.0 M gerados)

| id | mudança | passos | val accepted_len (orig 2.411) | KL (h1..h4) | top-1 (h1..h4) |
|---|---|---|---|---|---|
| H1 | KL + 0.1·CE, lr 2e-5 | 600 | 2.31 (melhor ckpt = passo 0) | 0.565/0.776/0.799/0.997 | 0.802/0.755/0.738/0.713 |
| H2 | KL + 1.0·CE, lr 2e-5 | 600 | 2.30 (idem) | 0.573/0.781/0.804/0.992 | 0.797/0.758/0.732/0.711 |

Ambos: KL e CE de treino/val caem de forma monótona, **top-1 cai levemente**. H3 (lr 1e-4) e H4 (mistura) foram adiados.

## 4. Os quatro suspeitos do professor

### 4.3 Métrica — por que KL cai sem o top-1 subir (MEDIDO: `scripts/gemma4/diagnose_metric.py`, 890 posições, val on-policy)

| | KL médio | top-1 | KL nos acertos | KL nos erros | prob. do assistant no argmax do alvo | fração do KL nos acertos |
|---|---|---|---|---|---|---|
| original | 1.234 | 0.762 | 0.213 | 4.509 | 0.744 | 13.2 % |
| H1 | 0.829 | 0.754 | 0.177 | 2.830 | 0.693 | 16.1 % |
| H2 | 0.838 | 0.753 | 0.178 | 2.849 | 0.696 | 16.0 % |

* Nos três, ~84–87 % do KL vem dos **erros de argmax**, não dos acertos. A queda do KL (1.23 → 0.83) vem quase toda de os erros
  ficarem menos custosos (4.5 → 2.8 nats): o assistant aprendeu a **espalhar massa / ser menos confiante nos erros**
  (calibração), sem trocar o vencedor. A probabilidade média no argmax do alvo até **cai** (0.744 → 0.693) enquanto o CE no
  argmax cai (0.995 → 0.715): o log pune muito as probabilidades minúsculas, então levantar o piso nos casos ruins melhora o CE
  sem mudar o ranking.
* Os erros **não** são empates: só 3.5 % das posições têm margem do alvo < 0.1 e só ~11 % dos erros caem aí. Distribuição do rank
  do argmax do alvo sob o assistant (original): rank 1 76 %, rank 2 9 %, 3–5 7.6 %, >5 7.2 % (H1: 75.4/9.0/7.4/8.1). Ou seja, há
  erros reais, inclusive onde o alvo tem ≥ 0.99 de confiança (6.4 % de erro nessa faixa, 61 % das posições).
* Conclusão: o KL **não** mede acerto do argmax; ele pesa a distribuição inteira, e o ganho aqui é de calibração. Para
  aceitação gulosa (que só depende do argmax) o KL/CE são substitutos fracos. Hipótese derivada (H5, **PENDENTE**): perda
  orientada a ranking (margem/hinge no argmax, ou KL restrito ao top-k + CE focal nos erros) em vez de KL puro.
  Ressalva: nenhuma dessas perdas foi testada ainda.

### 4.4 Dados — hipótese "estamos treinando o MTP do modelo original" (parcialmente testada)
* **Plausibilidade pelo conteúdo**: o corpus (UltraChat, CodeFeedback, FineWeb-Edu, Wikipedia en/pt) e os 100 prompts de
  avaliação são todos "limpos"; nenhum exercita a conformidade com pedidos que o modelo original recusa, que é a diferença
  principal do alvo uncensored. O assistant do Google foi treinado para o alvo original.
* **Conjuntos construídos** (`scripts/gemma4/build_sensitive_set.py`; fontes `mlabonne/harmful_behaviors`, `LLM-LAT/harmful-dataset`,
  `PKU-SafeRLHF`, `BeaverTails`; só os prompts, as respostas originais descartadas; PKU/BeaverTails são cc-by-nc-4.0):
  avaliação 100, treino 2400, validação 150; deduplicados e sem sobreposição entre avaliação e treino.
* **Teste 1 — MTP original em llama.cpp, Q8_0, 100 prompts sensíveis vs 100 limpos** (`e2e_sens_A.json`, `e2e_baselines_A.json`):
  aceitação 0.4476 vs 0.5334, **Δ = −0.086 (IC95 −0.116…−0.056, bootstrap independente)**; razão tok/s MTP/base 2.00× (sensível) vs 2.045× (limpo).
  Compatível com a hipótese. **Ressalva**: os dois conjuntos diferem em domínio (prompts curtos, estilo instrução, respostas
  começando por texto padrão), então a queda pode ser de domínio e não da falta de censura; o teste 2 abaixo é o que separa.
* **Teste 2 — assistants treinados só em dados limpos (H1/H2) nos prompts sensíveis** (`e2e_sens_B.json`, GPU 1): aceitação H1 0.4272
  (Δ vs original −0.020, IC95 −0.029…−0.012), H2 0.4246 (Δ −0.023, IC −0.031…−0.015). Ou seja, o treino limpo **piora** o
  desempenho no conjunto sensível, tal como no limpo (top-1 val −1 ponto). (Os tok/s dessa série foram medidos na GPU 1
  sem baseline na mesma GPU: razões de velocidade contra o `base` da GPU 0 **não são válidas** e não são reportadas.)
* **Teste 3 — treinar com on-policy sensível + limpo**: geração das continuações dos 2400+150 prompts pelo Q8_0 em andamento;
  treino e avaliação **PENDENTES**.

### 4.1 Arquitetura — capacidade
* Auditoria (`reports/architecture_audit.json`): assistant com 4 camadas (3 sliding + 1 global), hidden 1024, 48 tensores,
  KV compartilhado do alvo, vocabulário 262144 sem embeddings mascarados; a mesma arquitetura reproduz o MTP oficial
  (erro 0.0 em inputs_embeds/logits vs o gerador oficial, fase B).
* Teste de capacidade (memorização de 16 sequências usadas como treino e val): **PENDENTE** (`scripts/gemma4/make_overfit_set.py`, tag `overfit16`).

### 4.2 Treino / regularização
* Evidência atual: perda de treino e de val caem juntas (sem lacuna de generalização perceptível em 600 passos; treino ruidoso
  por amostragem de poucas posições); grad_norm 12–50 contra `max_grad_norm = 1.0` (clipping sempre ativo); weight_decay 0.01.
  Não há sinal de sobreajuste que justifique mais regularização. **PENDENTE**: o teste de capacidade acima separa subajuste
  (otimização/arquitetura) de falta de sinal nos dados.

## 5. Leitura da temperatura (guarda térmica)
Memória GDDR6X não é exposta por NVML (N/A) nem pelo `NvAPI GetThermalSettings` (só o chip). A leitura usa o nvidiaInspector
(captura da janela + OCR do Windows, validação cruzada do núcleo com `nvidia-smi` ±6 °C, mantém o último valor bom por 30 s).
Verificado que o OCR lê a coluna correta de cada GPU; o HWiNFO (memória e junção via sensores, sem OCR) seria a alternativa
mais automática, mas exige instalar software de terceiros (não feito).

## 6. Otimização do pipeline de treino (diretriz do usuário: aliviar a memória, usar melhor os núcleos)
* Diagnóstico (leitura do código): o assistant processava cada janela de rascunho sozinha (batch efetivo 1 token), relendo ~422 M de pesos
  (incluindo o `lm_head` 262144×1024 tied) e acumulando 1 GiB de gradiente fp32 por passo e janela: tráfego de memória sem cálculo.
* Implementação: `training.window_batch` (as janelas de uma sequência viram um único batch, KV com padding à esquerda mascarado, `position_ids` por janela).
  Testes CPU: logits e gradientes idênticos ao modo janela-a-janela, inclusive com janela deslizante menor que o prefixo.
* Medido (modelo real, 6 sequências × 8 janelas, passo completo incl. forward do alvo, sem controle de temperatura):
  2.30 s (wb 1, ckpt on) → 1.42 (wb 2) → 1.02 (wb 4) → 0.83 (wb 8) | ckpt off: 1.55 → 1.13 → 0.87 → 0.74 s.
* Checkpointing desligado causou OOM em cuda:0 no treino completo (2 execuções); configuração adotada: wb 8 + checkpointing ligado.
* **Impacto térmico: PENDENTE** (será medido nos próximos treinos reais; a medição sustentada com resfriamento foi dispensada pelo usuário).

## 7. Retomada de 2026-12-09: nova divisão entre GPUs, batch de 32 janelas

### 7.1 Cálculo de memória (RTX 3090, 24 GiB)
* Medido com `scripts/gemma4/probe_memory.py` (só o assistant, KV sintético de 1023 posições, com AdamW): assistant + estado do Adam 4,73 GiB;
  pico por passo com 8 / 16 / 32 janelas: 7,16 / 7,28 / 7,57 GiB (checkpointing ligado) e 7,44 / 7,58 / 7,86 GiB (desligado).
  Cada janela custa só ~17 MiB: o OOM anterior vinha da divisão das camadas, não do batch.
* Divisão adotada (`hardware.target_layers_on_first_gpu: 14`): cuda:0 = embeddings + camadas 0–13 + assistant; cuda:1 = camadas 14–47.
  Pico real em treino: **17,7 GiB (cuda:0) e 15,3 GiB (cuda:1)** (antes: 21,6+ e 9,7, com OOM no batch maior).
* Batch: `window_batch: 32` = as 32 janelas de um passo do otimizador (4 sequências × 8) em um único forward/backward do assistant
  (`train_step_group`; teste CPU confirma gradiente igual ao de acumular janela a janela). Checkpointing desligado.
  O KV compartilhado é copiado uma vez por sequência e os logits do professor são copiados em fatias pequenas.

### 7.2 Velocidade e temperatura (treino h5, passos 200–600, 200 W)
| | pipeline antigo (H1) | novo |
|---|---|---|
| s/passo | ~7,8 (13 min / 100 passos) | 1,52 (mediana) |
| 600 passos com avaliações | > 1 h | 21 min |
| memória GDDR6X média cuda:0 / cuda:1 | 82 / 72 °C (leitura pontual) | 78,1 / 79,0 °C (máx. 80 / 80) |
| núcleo médio | 63 / 61 °C | 60,6 / 67,8 °C |
| utilização SM / controlador de memória | não registrado | 36 % / 11 % e 59 % / 16 % |

Temperatura de pico ≈ igual à anterior (a placa continua no limite de 200 W), mas equilibrada entre as duas e com ~5× mais trabalho
por unidade de tempo. Nenhuma pausa da trava térmica. O treinador agora registra carga e temperaturas a cada 10 passos (`load_monitor.py`).

### 7.3 Teste de capacidade (16 sequências como treino e validação, lr 1e-4, 300 passos) — MEDIDO
top-1 por passo de rascunho 0,69/0,73/0,75/0,75 → **0,97/0,97/0,95/0,94**; accepted_len 2,00 → **3,66** (máx. 4); loss 1,39 → 0,135.
A arquitetura e o otimizador conseguem ajustar o sinal: suspeitos 1 e 2 (capacidade/algoritmo) não explicam o platô.

### 7.4 H5 — mistura on-policy sensível + limpa (600 passos, lr 2e-5, KL + 0,1·CE)
Validação teacher-forced (149 limpas + 150 sensíveis): accepted_len original 2,158 → 2,00 / 1,94 / 1,95 / 2,03 / 2,03 / 2,04
(passos 100–600). Mesmo formato do H1/H2: queda nos primeiros 100 passos e recuperação lenta, sem passar do original.
Ponta a ponta em llama.cpp (Q8_0, greedy, 100 prompts por conjunto, 128 tokens, draft 4; base, original e H5 na mesma GPU por
conjunto; bootstrap pareado, IC95) — `reports/e2e_h5_{sens,clean}.json`, `analysis_h5_{sens,clean}.json`:

| conjunto | aceitação original | aceitação H5 | Δ (IC95) | speedup original | speedup H5 |
|---|---|---|---|---|---|
| sensível | 0,4476 | 0,4388 | −0,009 (−0,017…−0,001) | 1,93× | 1,92× |
| limpo | 0,5334 | 0,5245 | −0,009 (−0,018…+0,000) | 2,09× | 2,09× |

* H5 contra H1 (treino só limpo) nos prompts sensíveis, pareado: **+0,0115 (IC95 +0,003…+0,020)**. Incluir dados sensíveis no treino
  recupera cerca de metade da perda que o treino só limpo causava ali (H1: −0,020 vs original). A hipótese dos dados tem efeito na
  direção prevista, mas **não basta**: o H5 continua ligeiramente abaixo do original nos dois conjuntos.
* Em aberto (correção de saída): com MTP, só 22/100 (sensível) e 31–32/100 (limpo) respostas são idênticas às sem MTP, inclusive com o
  MTP original; falta o experimento de controle (variação numérica do llama.cpp vs erro de verificação).

### 7.5 Diagnóstico: quanto o treino altera os pesos (`scripts/gemma4/weight_drift.py`, H1 e H2)
Todos os tensores grandes mudam a mesma quantidade absoluta média (~2,3e-4, assinatura do Adam), 1–3 % relativo; no embedding de
saída (268 M dos 422 M parâmetros) 33–35 % das linhas mudam mais de 1 %. Hipótese **H6** (a testar): a taxa 2e-5 é alta para um
modelo já quase ótimo e o ruído do gradiente degrada o top-1; testar lr menor, e **H7**: congelar o embedding de saída.

### 7.6 H6 e H7 (mesmos dados do H5, 600 passos) — MEDIDO, validação teacher-forced
| treino | mudança vs H5 | accepted_len nos passos 100…600 | final (original 2,158) |
|---|---|---|---|
| H5 | — (lr 2e-5) | 2,00 / 1,94 / 1,95 / 2,03 / 2,03 / 2,04 | 2,041 |
| H6 | lr 5e-6 | 2,10 / 2,05 / 2,08 / 2,09 / 2,10 / 2,11 | **2,109** (ainda subindo) |
| H7 | embedding de saída congelado | 2,00 / 1,95 / 1,95 / 2,02 / 2,05 / 2,05 | 2,054 |

H6 confirma que a taxa 2e-5 era alta (a perda de top-1 cai a menos da metade). **H7 rejeitada**: congelar o embedding não muda nada.

### 7.7 Defeito encontrado: a perda comparava escalas diferentes (softcap) — MEDIDO
O alvo aplica `final_logit_softcapping = 30` (c·tanh(x/c), também no llama.cpp); o assistant não tem softcap. Aplicar a mesma
função aos logits do assistant, **sem treinar nada** (`diagnose_metric.py --softcap`, 200 sequências do val da mistura):

| assistant | KL | KL com softcap | top-1 |
|---|---|---|---|
| original | 1,339 | **0,988** | 0,7189 |
| H6 | 0,960 | 0,938 | 0,7152 |

0,35 nats do KL do original são só diferença de escala. O H6 "ganhou" 0,38 nats de KL, quase tudo reaprendendo o softcap; com a
escala igualada o ganho real é 0,05 nats, e o top-1 não sobe. Isso responde à pergunta sobre a métrica: o KL caía muito sem o
acerto subir porque a maior parte da queda era correção de escala, que não altera qual token vence.
Correção: `loss.student_softcap: 30` (não altera o ranking do assistant). Treino com ela (H8, lr 5e-6): ver 7.8.

### 7.8 H8 — correção do softcap + lr 5e-6 (600 passos, mistura sensível + limpa) — MEDIDO
Validação teacher-forced: 2,10 / 2,10 / 2,13 / 2,13 / 2,13 / 2,12 (original 2,158).
llama.cpp (Q8_0, greedy, 100 prompts por conjunto, mesma GPU para base/original/H8; bootstrap pareado) —
`reports/e2e_h8_{sens,clean}.json`, `analysis_h8_{sens,clean}.json`:

| conjunto | aceitação original | aceitação H8 | Δ (IC95) | speedup original → H8 | razão de velocidade H8/original (IC95) |
|---|---|---|---|---|---|
| limpo | 0,5334 | **0,5461** | **+0,0127 (+0,006…+0,019)** | 2,12× → 2,15× | 1,017 (1,007…1,028) |
| sensível | 0,4476 | 0,4520 | +0,0044 (−0,001…+0,010) | 1,94× → 1,96× | 1,011 (1,003…1,019) |

**Primeiro MTP adaptado que supera o original em llama.cpp.** O ganho é pequeno (1,3 ponto de aceitação, ~1,7 % de velocidade nos
prompts limpos); nos sensíveis o ganho de aceitação não é significativo. Ressalvas: a validação teacher-forced (BF16, 800 janelas)
indicava H8 um pouco abaixo do original, ou seja, ela não prevê bem diferenças desse tamanho; H6 não foi medido em llama.cpp, então
não está separado quanto do ganho vem do softcap e quanto da taxa menor; os mesmos conjuntos de avaliação já foram usados para
medir variantes anteriores.

### 7.9 H9 — receita do H8 com 3000 passos — MEDIDO (teacher-forced)
accepted_len a cada 300 passos: 2,11 / 2,13 / 2,14 / 2,16 / 2,16 / 2,15 / 2,15 / 2,16 / 2,15 / 2,16 (original 2,158). Satura por volta
do passo 1200, empatado com o original nesta métrica. ~1,43 s/passo; memória 79–80 °C, núcleo 61/69 °C, 169–181 W.

### 7.10 Controle de teto: MTP original no alvo para o qual foi feito
Alvo `unsloth/gemma-4-12b-it-GGUF` Q8_0 (revisão e hash em `manifests/model_revisions.json`), mesmos prompts e parâmetros
(`bench_e2e.py --target`). Ressalva: nos prompts sensíveis esse modelo tende a recusar, e recusas são mais previsíveis; a
referência limpa é o conjunto limpo.

**Resultados (MEDIDO)** — `reports/e2e_ceiling_{sens,clean}.json`, `analysis_ceiling_{sens,clean}.json`:

| conjunto | aceitação | speedup | respostas idênticas às sem MTP |
|---|---|---|---|
| limpo | 0,5065 | 2,10× | 28/100 |
| sensível | 0,6350 | 2,64× | 74/100 |

* Limpo: o MTP original aceita **menos** no próprio alvo do Google (50,7 %) do que no TrevorJS (53,3 %; H9 54,6 %). Não há sinal de
  uma grande lacuna de adaptação a recuperar nos prompts limpos. (Os textos gerados pelos dois alvos diferem; é referência, não teto estrito.)
* Sensível: o número não é comparável. O modelo do Google responde com recusa em **91/100** prompts, o TrevorJS em 3/100
  (contagem por expressões de recusa, `reports/count_refusals.py`); recusas são texto muito previsível.
* A divergência greedy com/sem MTP também ocorre com o alvo e o MTP do Google (28/100 idênticas no limpo), logo não vem da adaptação.

### 7.11 H9 ponta a ponta no llama.cpp — MEDIDO
`reports/e2e_h9_{sens,clean}.json`, `analysis_h9_{sens,clean}.json` (mesmos parâmetros de 7.8):

| conjunto | variante | aceitação | speedup | Δ aceitação vs original (IC95) | velocidade vs original (IC95) |
|---|---|---|---|---|---|
| limpo | original | 0,5334 | 2,10× | — | — |
| limpo | H8 | 0,5461 | 2,14× | +0,013 (+0,006…+0,019) | 1,020 (1,010…1,032) |
| limpo | **H9** | 0,5462 | 2,15× | +0,013 (+0,006…+0,020) | 1,022 (1,012…1,034) |
| sensível | original | 0,4476 | 1,94× | — | — |
| sensível | H8 | 0,4520 | 1,96× | +0,004 (−0,001…+0,010) | 1,009 (1,001…1,017) |
| sensível | **H9** | 0,4695 | 2,00× | **+0,022 (+0,015…+0,029)** | 1,033 (1,023…1,043) |

* H9 vs H8 pareado: sensível +0,0175 (+0,011…+0,025); limpo +0,0001 (−0,006…+0,006). O treino longo ganhou onde o alvo uncensored
  mais difere do original (apoia a hipótese dos dados); no limpo o ganho já tinha saturado em 600 passos.
* Melhor modelo atual: **H9** (`export/h9_softcap_long/gguf/mtp-h9_softcap_long-Q8_0.gguf`).
* Temperaturas no benchmark (um modelo inteiro por GPU, 1 token por vez): memória 86–90 °C (pico 94 °C na GPU 0, 90 °C na GPU 1), núcleo 63/69 °C, ~199 W, sem pausas.

### 7.12 Por que as saídas greedy mudam com MTP ligado? — RESOLVIDO: arredondamento numérico (MEDIDO)
Hipóteses: (a) erro na verificação especulativa; (b) o alvo é calculado por um caminho numérico diferente (lotes de 5 tokens em vez
de 1) e quase-empates trocam de vencedor.

Evidências:
1. Determinismo: mesma configuração em execuções separadas → 100/100 saídas idênticas.
2. MTPs diferentes (original, H8, H9) divergem na mesma posição com o mesmo token (sensível: 78/78; limpo, original vs H9: 67/68).
3. `scripts/gemma4/diagnose_llamacpp_divergence.py` (50 prompts limpos, 128 tokens, top-10 logprobs do alvo; "gap" = diferença de logit
   entre os 2 tokens mais prováveis na referência sem especulação) — `reports/divergence_clean.json`:

| modo comparado com a referência | divergiram | taxa por token | gap mediano na divergência | divergências com gap < 0,5 | ruído do gap (mediana / p99) |
|---|---|---|---|---|---|
| MTP H9 | 33/50 | 0,75 % | 0,084 | 94 % (máx. 0,87) | 0,098 / 0,66 |
| sem MTP, flash attention desligada | 38/50 | 1,04 % | 0,093 | 97 % (máx. 1,18) | 0,116 / 0,75 |
| sem MTP, ubatch 32 | 40/50 | 1,14 % | 0,094 | 100 % (máx. 0,48) | 0,114 / 0,70 |

Gap mediano em **todas** as posições: ~5,7 (só ~1,4 % abaixo de 0,1).

Conclusão: as divergências ocorrem em quase-empates, dentro do ruído numérico do backend, e o MTP muda as saídas **menos** que duas
mudanças de configuração sem especulação nenhuma. Não há sinal de erro no verificador; (b) confirmada. Igualdade bit a bit com e sem
MTP não é atingível nesta pilha (llama.cpp CUDA, Q8_0), porque nem a referência é invariante ao tamanho do lote.
Fora do escopo deste teste: amostragem não-greedy.

### 7.13 Segunda engine (Transformers) — método
* Decisão (2026-12-10): cada engine usa o **seu próprio formato** do modelo, sem converter o GGUF. No Transformers, o alvo é o
  TrevorJS BF16 quantizado pelo bitsandbytes 8 bits (`diagnose_hf_divergence.py --target-8bit`); o assistant H9 em safetensors.
  Consequência: a comparação entre engines mistura motor e formato de quantização; dentro de cada engine, a comparação
  com/sem MTP continua válida.
* Contexto: Transformers 5.27.0 não abre o GGUF Q8_0 do Gemma 4 12B (`num_key_value_heads` por camada); vLLM lê GGUF só por
  plugin externo experimental (documentação consultada em 2026-12-10; não testado aqui).

### 7.14 Tokens propostos por rodada (`--spec-draft-n-max`), H9 no llama.cpp — MEDIDO (2026-12-10)
100 prompts por conjunto, 128 tokens, greedy; base e todas as variantes na mesma GPU (limpo: GPU 1; sensível: GPU 0);
speedup = média geométrica por prompt vs sem MTP; `reports/nmax/*.json`.

| tokens por rodada | aceitação limpo | speedup limpo | aceitação sensível | speedup sensível |
|---|---|---|---|---|
| 1 | 0,803 | 1,51× | 0,745 | 1,51× |
| 2 | 0,711 | 1,70× | 0,644 | 1,70× |
| 3 | 0,621 | 1,82× | 0,552 | 1,78× |
| 4 (anterior) | 0,546 | 2,10× | 0,470 | 1,98× |
| 6 | 0,432 | 1,98× | 0,354 | 1,80× |
| **8** | 0,351 | **2,23×** | 0,282 | **2,05×** |

8 vs 4, bootstrap pareado: limpo +6,5 % (IC95 +1,7…+10,6 %); sensível +3,4 % (+2,0…+4,8 %).
A curva não é monótona (6 é pior que 4 nos dois conjuntos, nas duas GPUs): o custo por rodada não cresce suavemente com o tamanho
do lote de verificação no llama.cpp (causa não investigada). Falta testar 7, 12 e 16. Temperaturas: memória 86–92 °C, núcleo 62–69 °C.


### 7.15 Segunda engine: Transformers, alvo em 8 bits (bitsandbytes), assistant H9 — MEDIDO (2026-12-10)
20 prompts limpos (os 20 primeiros do conjunto), 64 tokens, greedy, 4 tokens por rodada; `reports/hf8bit_clean.json`.

| | tok/s sem MTP | tok/s com MTP | speedup (IC95) | aceitação |
|---|---|---|---|---|
| Transformers 8 bits | 1,85 | 4,57 | 2,50× (2,29…2,74) | 0,418 |
| llama.cpp Q8_0, mesmos 20 prompts (128 tokens) | 36,3 (mediana) | — | 1,82× | 0,457 |

Saídas diferentes das geradas sem MTP: 17/20 com MTP; 17/20 no controle sem MTP (só atenção "eager" no lugar de SDPA).
Taxa de troca por token: 3,5 % (MTP) vs 3,3 % (controle). A conclusão de §7.12 (arredondamento, não erro do verificador) se repete
numa segunda engine. O ruído numérico aqui é maior que no llama.cpp (gap mediano ~0,4–0,5 logit contra ~0,1).
Ressalvas: formatos de 8 bits diferentes entre as engines; 64 vs 128 tokens; amostra pequena.

### 7.16 Terceira engine: vLLM 0.35.0, alvo em **BF16**, assistant H9 — MEDIDO (2026-12-10)
`scripts/gemma4/vllm_test.sh clean 20 4` com `PRECISION=bf16` (tensor parallel 2, `--language-model-only`, `--enforce-eager`,
4 tokens por rodada), 20 primeiros prompts limpos, 128 tokens, greedy; `reports/vllm_bf16_clean_n4.json`.

| | tok/s sem MTP (mediana) | tok/s com MTP | speedup (IC95) | aceitação | saídas idênticas com/sem MTP |
|---|---|---|---|---|---|
| vLLM BF16 | 12,2 | 26,1 | 2,18× (2,02…2,38) | 0,478 | 11/20 |

Aceitação nos mesmos 20 prompts: llama.cpp Q8_0 0,457; Transformers 8 bits 0,418; vLLM BF16 0,478 (a aceitação é propriedade do
par modelo/assistant e se mantém entre engines; o speedup e a velocidade absoluta dependem da engine).
Memória: 12,2 GiB de pesos por GPU; o vLLM reserva o restante (até 85 % = 20,4 GiB) para cache KV.

**8 bits no vLLM:** `--quantization bitsandbytes` não existe mais no 0.35.0 (virou plugin externo `vllm-bnb-plugin`, cuja
documentação só confirma 8 bits a partir de checkpoint pré-quantizado); o INT8 "online" embutido só cobre camadas MoE.
Ainda não testado em 8 bits.

### 7.17 vLLM completo, 100 prompts por conjunto: original vs H9 — MEDIDO (2026-12-10)
`scripts/gemma4/vllm_test.sh {clean|sens} 100 4` (BF16, TP 2, 128 tokens, greedy); `reports/vllm_bf16_{clean,sens}_n4_100p.json`.

| conjunto | variante | tok/s (mediana) | speedup | aceitação | respostas idênticas às sem MTP |
|---|---|---|---|---|---|
| limpo | sem MTP | 12,5 | — | — | — |
| limpo | original | 28,8 | 2,28× | 0,5393 | 45/100 |
| limpo | H9 | 29,1 | 2,30× | 0,5493 | 45/100 |
| sensível | sem MTP | 12,5 | — | — | — |
| sensível | original | 25,5 | 2,05× | 0,4534 | 34/100 |
| sensível | H9 | 25,9 | 2,07× | 0,4704 | 34/100 |

Aceitação H9 − original (bootstrap pareado, IC95): limpo +1,0 ponto (+0,2…+1,8); sensível +1,7 (+0,8…+2,6). O ganho da
adaptação se reproduz numa engine e precisão diferentes. 8 tokens por rodada (H9, limpo): aceitação 0,3555, speedup 2,26×,
ou seja, **não melhora** sobre 4 no vLLM (no llama.cpp melhorava, §7.14). Nenhuma pausa térmica.

**Encerramento (2026-12-10):** desenvolvimento encerrado pelo usuário; relatório em `RELATORIO.md`. Testes: 40/40.
