# Relatório final: adaptação do MTP do Gemma 4 12B ao modelo TrevorJS

Desenvolvimento encerrado em 10/12/2026. Todos os números deste relatório foram medidos; o que não foi medido está marcado
como **n/m** ou listado na seção 8. O registro detalhado, experimento por experimento, está em [EXPERIMENTS.md](EXPERIMENTS.md).

## 1. Resumo

**Objetivo.** Adaptar o assistant MTP oficial (`google/gemma-4-12B-it-assistant`) ao modelo congelado
`TrevorJS/gemma-4-12B-it-uncensored`, para uso em Q8_0 no llama.cpp. O MTP propõe vários tokens de uma vez e o modelo
principal confere cada um; quanto mais propostas aceitas, mais rápida a geração.

**Resultado.** O melhor modelo é o **H9**. Ele supera o MTP original, por uma margem pequena:

| llama.cpp, 4 tokens por rodada | Prompts limpos | Prompts sensíveis |
|---|---|---|
| Tokens aceitos: original → H9 | 53,3% → **54,6%** | 44,8% → **47,0%** |
| Tokens/s: sem MTP → original → H9 | 33,7 → 71,8 → **72,9** | 29,3 → 57,0 → **58,8** |
| Aceleração com H9 | **2,14×** | **2,00×** |

Quase todo o ganho de velocidade vem de usar MTP; adaptá-lo acrescentou pouco sobre o original (de 2% a 3% no llama.cpp, de 1%
a 2% no vLLM). A vantagem na parcela aceita se confirmou no vLLM: +1,0 ponto nos prompts limpos e +1,7 nos sensíveis.

No llama.cpp, o ajuste que mais acelerou sem treinar nada foi propor **8 tokens por rodada** em vez de 4 (2,23× nos limpos e
2,05× nos sensíveis). No vLLM isso não ajudou: lá, mantenha 4.

**Para usar no llama.cpp:**

```bash
llama-server -m gemma-4-12B-it-uncensored-Q8_0.gguf \
  --model-draft mtp-h9_softcap_long-Q8_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 8 -ngl 999 -fa on
```

## 2. Restrições e ambiente

* O modelo principal (12B) nunca foi alterado; só o assistant (422,9 milhões de parâmetros) foi treinado.
* 2× RTX 3090 (24 GiB cada) limitadas a 200 W, 128 GB de RAM, Windows 11 com Docker Desktop (sem WSL).
* llama.cpp build 13112 (commit `0a59041`), Transformers 5.27.0, vLLM 0.35.0.
* Modelos e dados baixados do zero, com SHA256 conferido; revisões em `datasets/manifests/model_revisions.json`.
* Temperatura da memória das GPUs: ~80 °C nos treinos, 86–94 °C nas medições do llama.cpp, sob uma trava automática que pausa
  o trabalho a 100 °C.
* Testes automatizados no encerramento: **40 de 40 passaram** (incluindo os 5 que usam GPU ou os modelos reais).

## 3. Como o MTP do Gemma 4 funciona

Não é um modelo de rascunho comum. O assistant tem 4 camadas, **não calcula suas próprias chaves e valores de atenção**: ele lê
o cache do modelo principal (camadas 46 e 47, descobertas pela configuração). Recebe o último estado oculto do modelo principal
e o embedding do último token; nos passos seguintes do rascunho, realimenta o **próprio** estado projetado.

Antes de treinar, esse contrato foi reproduzido nos checkpoints reais com erro máximo 0,0 em relação ao gerador oficial do
Transformers. Um detalhe que a especificação trazia deslocado em uma posição foi corrigido por essa comparação.

## 4. Linha do tempo do desenvolvimento

### 4.1 Auditoria e compatibilidade
Conferência da arquitetura, dos hashes e do vocabulário (idêntico nos dois modelos); carga em duas GPUs; verificação do
contrato acima. O modelo convertido por nós teve a mesma aceitação que a conversão do Unsloth (55,4%), o que validou o conversor.

### 4.2 Piloto 1: primeiro treino
Treino com texto cru. A perda caiu muito, mas no llama.cpp o modelo ficou **abaixo** do original. A investigação encontrou um erro
de tokenização que deixava os dados de conversa e código fora do treino.

### 4.3 H1 e H2: dados gerados pelo próprio modelo principal
Corpus de 4.173 exemplos (2,24 milhões de tokens) gerados pelo TrevorJS Q8_0. Mesmo resultado: a perda caía e o acerto não subia.
Dar mais peso à entropia cruzada (H2) não mudou nada.

### 4.4 Por que a perda caía sem o acerto subir
A análise mostrou que o ganho era de **calibração**: o assistant ficava menos confiante quando errava, sem passar a acertar mais.
A aceitação depende só de qual token fica em primeiro lugar, e a perda medida mede a distribuição inteira.

### 4.5 Hipótese dos dados
O assistant original foi treinado para o Gemma censurado, e nossos dados eram todos "limpos". Montamos conjuntos de prompts
sensíveis (2.400 de treino, 150 de validação, 100 de avaliação, sem sobreposição). O MTP original se saía bem pior neles
(44,8% contra 53,3% de aceitação), e treinar só com dados limpos piorava ainda mais.

### 4.6 Pipeline de treino
O assistant processava uma janela por vez. Passando a processar 32 em um único lote e redividindo as camadas entre as placas
(14 e 34), o tempo por passo caiu de cerca de 7,8 s para 1,5 s, com as duas GPUs perto de 80 °C na memória. Um teste de
capacidade (decorar 16 sequências) levou o acerto de ~73% para ~95%: a arquitetura e o otimizador não eram o limite.

### 4.7 H5, H6 e H7: dados misturados e taxa de aprendizado
H5 misturou dados limpos e sensíveis e recuperou parte da perda, sem passar o original. Reduzir a taxa de aprendizado de 2e-5
para 5e-6 (H6) cortou mais da metade da degradação. Congelar o embedding de saída (H7) não teve efeito.

### 4.8 O defeito principal: escalas diferentes (H8)
O modelo principal comprime seus logits (*softcap* 30); o assistant não. A perda comparava as duas escalas diretamente, e o
treino gastava esforço corrigindo isso. Aplicar a mesma função ao assistant **sem treinar nada** já reduzia a divergência do
original de 1,339 para 0,988, com o acerto inalterado. Com a correção e a taxa menor, o **H8** foi o primeiro a superar o original.

### 4.9 H9: treino longo
A mesma receita por 3.000 passos (~1,5 h). Nos prompts limpos o ganho já tinha saturado; nos sensíveis cresceu de +0,4 para
+2,2 pontos. É o modelo final.

### Resumo das gerações

| Geração | O que mudou | Passos | Taxa | Resultado |
|---|---|---|---|---|
| Original | assistant do Google, sem treino | — | — | referência |
| Piloto 1 | texto cru | 800 | — | pior (erro nos dados) |
| H1 | dados gerados pelo modelo principal | 600 | 2e-5 | pior |
| H2 | H1 com mais peso na entropia cruzada | 600 | 2e-5 | pior |
| H5 | mistura de dados limpos e sensíveis | 600 | 2e-5 | um pouco pior |
| H6 | H5 com taxa menor | 600 | 5e-6 | melhor que H5 na validação |
| H7 | H5 com embedding de saída congelado | 600 | 2e-5 | igual a H5 |
| H8 | H6 com correção de escala (*softcap*) | 600 | 5e-6 | **supera o original** |
| H9 | H8 mais longo | 3.000 | 5e-6 | **melhor** |

(H3 e H4 foram planejados e adiados.)

## 5. Desempenho das gerações contra o MTP original

![Aceitação e aceleração de cada geração](figures/geracoes.png)

| Geração | Aceitos, limpos | Aceitos, sensíveis | Aceleração, limpos | Aceleração, sensíveis |
|---|---|---|---|---|
| Original | 53,3% | 44,8% | 2,10× | 1,94× |
| Piloto 1 | 51,2% | n/m | 2,01× | n/m |
| H1 | n/m | 42,7% | n/m | n/m |
| H2 | n/m | 42,5% | n/m | n/m |
| H5 | 52,4% | 43,9% | 2,09× | 1,92× |
| H8 | 54,6% | 45,2% | 2,14× | 1,96× |
| H9 | **54,6%** | **47,0%** | **2,14×** | **2,00×** |

![Diferença de cada geração em relação ao original, com intervalo de confiança](figures/geracoes_vs_original.png)

O ganho do H9 é estatisticamente distinguível de zero nos dois conjuntos. O do H8 só nos prompts limpos.

![Curvas de validação durante o treino](figures/treino.png)

A validação feita durante o treino coloca o H9 empatado com o original, mas no llama.cpp ele fica acima: ela não resolve
diferenças desse tamanho. Por isso a decisão final foi tomada sempre pela medição no llama.cpp.

## 6. Velocidade com e sem MTP

### 6.1 Tokens por segundo em cada engine

![Tokens por segundo com e sem MTP em cada engine](figures/tokens_por_segundo.png)

| Engine (prompts limpos) | Sem MTP | Com MTP original | Com H9 | Aceleração com H9 |
|---|---|---|---|---|
| llama.cpp, Q8_0 | 33,7 tok/s | 71,8 tok/s | **72,9 tok/s** | 2,14× |
| vLLM, BF16 | 12,5 tok/s | 28,8 tok/s | **29,1 tok/s** | 2,30× |
| Transformers, 8 bits | 1,8 tok/s | n/m | **4,6 tok/s** | 2,50× |

Tokens por segundo: mediana por prompt (no Transformers, média sobre 20 prompts de 64 tokens). Aceleração: média geométrica
por prompt. O MTP mais que dobra a velocidade nas três engines.

### 6.2 Latência e memória (llama.cpp, mediana)

| Prompts | Configuração | Tokens/s | Tempo até o 1º token | Intervalo entre tokens | Pico de memória |
|---|---|---|---|---|---|
| limpos | sem MTP | 33,7 | 205 ms | 29,6 ms | 12,6 GiB |
| limpos | MTP original | 71,8 | 209 ms | 13,9 ms | 13,0 GiB |
| limpos | H9 | 72,9 | 209 ms | 13,7 ms | 13,0 GiB |
| sensíveis | sem MTP | 29,3 | 75 ms | 34,2 ms | 12,3 GiB |
| sensíveis | MTP original | 57,0 | 75 ms | 17,5 ms | 12,8 GiB |
| sensíveis | H9 | 58,8 | 75 ms | 17,0 ms | 12,8 GiB |

O MTP custa cerca de 0,5 GiB de memória e não atrasa o primeiro token. Os dois conjuntos rodaram em placas diferentes:
compare velocidades só dentro do mesmo conjunto.

### 6.3 Tokens propostos por rodada

![Aceleração por número de tokens propostos](figures/tokens_por_rodada.png)

| Tokens por rodada | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| Aceleração, limpos | 1,51× | 1,70× | 1,82× | 2,10× | 1,98× | **2,23×** |
| Aceleração, sensíveis | 1,51× | 1,70× | 1,78× | 1,98× | 1,80× | **2,05×** |
| Aceitos, limpos | 80,3% | 71,1% | 62,1% | 54,6% | 43,2% | 35,1% |
| Aceitos, sensíveis | 74,5% | 64,4% | 55,2% | 47,0% | 35,4% | 28,2% |

A tabela é do llama.cpp. No vLLM (100 prompts limpos), 8 tokens deu 2,26× contra 2,30× com 4: o melhor valor depende da engine.

### 6.4 Outras engines

![O H9 em três engines](figures/engines.png)

A parcela aceita fica parecida nas três: o MTP adaptado não depende do llama.cpp. A aceleração e a velocidade absoluta
dependem bastante da engine. Cada uma usa o seu próprio formato do modelo, então não é uma comparação em condições iguais.

### 6.5 MTP original contra H9 no vLLM

![MTP original e H9 no vLLM](figures/vllm_original_h9.png)

| vLLM 0.35.0, BF16, 100 prompts por conjunto | Tokens/s | Aceleração | Tokens aceitos | Tempo até o 1º token |
|---|---|---|---|---|
| Limpos, sem MTP | 12,5 | — | — | 131 ms |
| Limpos, MTP original | 28,8 | 2,28× | 53,9% | 247 ms |
| Limpos, H9 | **29,1** | **2,30×** | **54,9%** | 244 ms |
| Sensíveis, sem MTP | 12,5 | — | — | 82 ms |
| Sensíveis, MTP original | 25,5 | 2,05× | 45,3% | 192 ms |
| Sensíveis, H9 | **25,9** | **2,07×** | **47,0%** | 188 ms |

Diferença na parcela aceita, H9 menos original (intervalo de 95%): limpos +1,0 ponto (0,2 a 1,8); sensíveis +1,7 (0,8 a 2,6).
É o mesmo padrão do llama.cpp, em outra engine e outra precisão. Diferente do llama.cpp, no vLLM o MTP atrasa o primeiro
token em cerca de 0,1 s.

## 7. O MTP altera as respostas?

Com decodificação *greedy*, as respostas com e sem MTP nem sempre são idênticas. Para saber se era erro na verificação,
comparamos com mudanças que não envolvem MTP:

![Parcela de respostas diferentes com MTP e nos controles](figures/respostas_alteradas.png)

| Comparado com a referência sem MTP | Respostas diferentes |
|---|---|
| llama.cpp, com MTP | 33 de 50 |
| llama.cpp, sem MTP, sem *flash attention* | 38 de 50 |
| llama.cpp, sem MTP, lote interno de 32 | 40 de 50 |
| Transformers, com MTP | 17 de 20 |
| Transformers, sem MTP, atenção *eager* | 17 de 20 |

As diferenças aparecem onde os dois tokens mais prováveis estão quase empatados, e o arredondamento decide. O MTP muda
respostas tanto quanto (ou menos que) um ajuste interno qualquer. Não há sinal de erro no verificador.

No vLLM, as respostas com MTP foram idênticas às sem MTP em 45 de 100 prompts limpos e 34 de 100 sensíveis, o mesmo número
com o MTP original e com o H9. Não rodamos um controle sem MTP nessa engine.

**Controle no modelo do Google.** O MTP original no modelo para o qual foi feito aceita 50,7% nos prompts limpos, menos do que
no TrevorJS (53,3%). Isso indica que não havia uma grande perda de compatibilidade a recuperar, o que explica o ganho
modesto da adaptação. (Nos sensíveis o número não é comparável: o modelo do Google recusa 91 de 100 pedidos, e recusas são
fáceis de prever.)

## 8. Limitações e o que não foi feito

* **Amostragem não-greedy não foi validada.** A correção das saídas foi verificada só em *greedy*.
* Só foram medidas respostas de até 128 tokens; não há medição com contextos longos.
* Base de comparação HauhauCS não executada (repositório não identificado). O modelo principal em BF16 não foi medido no
  llama.cpp.
* 5, 7 e mais de 8 tokens por rodada não foram testados no llama.cpp; no vLLM só 4 e 8 (este nos prompts limpos).
* Uma perda voltada a acertar o primeiro lugar (em vez da distribuição inteira) é a hipótese mais promissora que ficou sem teste.
* Os mesmos prompts de avaliação foram usados para comparar todas as gerações.
* O H6 não foi medido no llama.cpp, então não se separa quanto do ganho do H8 vem da correção de escala e quanto da taxa menor.
* O vLLM não foi testado em 8 bits.
* **Licença:** parte dos dados sensíveis (PKU-SafeRLHF, BeaverTails) é CC BY-NC 4.0. Verifique antes de qualquer uso comercial
  dos modelos treinados com eles (H5 em diante).

## 9. Como reproduzir

São os comandos usados no desenvolvimento (a sequência inteira não foi reexecutada do zero para este relatório).
Comandos em Git Bash, na raiz do repositório. `scripts/dev/dr.sh "<cmd>"` roda o comando no container com as GPUs.
Antes: GPUs a 200 W e a trava térmica rodando no Windows (`scripts\dev\thermal_guard.ps1`, com o nvidiaInspector aberto).

```bash
# 1. Modelos, llama.cpp e dados
scripts/dev/dr.sh "uv run python scripts/gemma4/download_models.py"
scripts/dev/dr.sh "bash scripts/gemma4/build_llama_cpp.sh 0a59041a37667478c8dd35f5b37ed264455372ef"
scripts/dev/dr.sh "uv run python scripts/gemma4/download_datasets.py --config configs/p2.yaml"
scripts/dev/dr.sh "uv run python scripts/gemma4/build_corpus.py --config configs/p2.yaml --tag p2"
scripts/dev/dr.sh "uv run python scripts/gemma4/build_eval_set.py --config configs/p2.yaml"
scripts/dev/dr.sh "uv run python scripts/gemma4/build_sensitive_set.py --config configs/p2.yaml"

# 2. Respostas geradas pelo modelo principal (limpas; as sensíveis usam --prompts-file e --suffix sens_train / sens_val)
scripts/dev/dr.sh "uv run python scripts/gemma4/generate_onpolicy.py --config configs/p2.yaml --tag p2 --out-tag p2 --suffix greedy --n-predict 256 --temperature 0 --slots 4 --gpus 0,1"

# 3. Mistura limpa + sensível
scripts/dev/dr.sh "uv run python scripts/gemma4/build_mixture.py --config configs/p2.yaml --out-tag p2_sens_mix --part p2/onpolicy_greedy_train.npz:1 --part p2/onpolicy_sens_train_train.npz:1 --val p2/onpolicy_greedy_val.npz --val p2/onpolicy_sens_val_train.npz"

# 4. Treino do H9 e exportação para GGUF
scripts/dev/dr.sh "bash scripts/gemma4/run_experiment.sh h9_softcap_long p2_sens_mix --set training.learning_rate=5e-6 --set loss.student_softcap=30 --set training.max_steps=3000 --set training.eval_steps=300"

# 5. Medição no llama.cpp (trocar --prompts para o conjunto sensível)
scripts/dev/dr.sh "uv run python scripts/gemma4/bench_e2e.py --config configs/p2.yaml --variant base=none --variant google_original=\$GEMMA4_MTP_ROOT/export/gguf-original/mtp-google-original-Q8_0.gguf --variant h9_long=\$GEMMA4_MTP_ROOT/export/h9_softcap_long/gguf/mtp-h9_softcap_long-Q8_0.gguf --gpu 1 --output \$GEMMA4_MTP_ROOT/reports/e2e_h9_clean.json"

# 6. vLLM (BF16): sem MTP, original e H9
bash scripts/gemma4/vllm_test.sh clean 100 4
bash scripts/gemma4/vllm_test.sh sens 100 4

# 7. Gráficos deste relatório (no Windows, com matplotlib)
python scripts/gemma4/plot_results.py
```

## 10. Onde estão os arquivos

Em `%USERPROFILE%\gemma4-mtp-data\gemma4-12b\`:

| Item | Caminho |
|---|---|
| MTP final (llama.cpp) | `export\h9_softcap_long\gguf\mtp-h9_softcap_long-Q8_0.gguf` |
| MTP final (Transformers, vLLM) | `export\h9_softcap_long\safetensors\` |
| MTP original convertido | `export\gguf-original\mtp-google-original-Q8_0.gguf` |
| Modelo principal Q8_0 | `source\trevorjs-q8-gguf\gemma-4-12B-it-uncensored-Q8_0.gguf` |
| Medições | `reports\` |
| Treinos e checkpoints | `runs\` |
