# RESUME — como retomar o fluxo após o reinício da máquina

> **Limpeza de disco em 2026-12-10 (a pedido do usuário):** foram apagados `source/` (modelos baixados), `checkpoints/`, os pesos `runs/*/best` e `runs/*/last`, todos os exports exceto `export/h9_softcap_long/` e as imagens Docker do vLLM. Ficaram o H9, datasets, relatórios, logs e o `llama.cpp`. Para reproduzir qualquer etapa é preciso baixar os modelos de novo; os treinos não podem ser retomados.

## >>> ESTADO MAIS RECENTE: 2026-12-10 — DESENVOLVIMENTO ENCERRADO <<<
* O usuário encerrou o desenvolvimento. **Relatório final: `docs/gemma4/RELATORIO.md`** (gráficos: `python scripts/gemma4/plot_results.py`).
* Melhor modelo: **H9** (`export/h9_softcap_long/gguf/mtp-h9_softcap_long-Q8_0.gguf`); no llama.cpp usar
  `--spec-draft-n-max 8`, no vLLM 4.
* Nada em execução. Testes: 40/40.
* Se o trabalho for retomado: o limite de potência das GPUs volta ao padrão a cada reinício (usar só com 200 W, ajustado pelo
  usuário); abrir o Docker Desktop; iniciar a trava térmica (`scripts\dev\thermal_guard.ps1`) com o nvidiaInspector aberto.
* Ideias não testadas: loss sensível a ranking; baseline HauhauCS; sampling não-greedy; contextos longos.

---

## Histórico: pausa de 2026-12-09 à tarde (tempestade)
**Nenhum container nem treino em execução** (`docker ps` vazio). Tudo está em disco. A seção "Estado no momento da pausa" abaixo é histórica (pausa de 2026-12-08).

Feito e medido nesta sessão (detalhes e números em `docs/gemma4/EXPERIMENTS.md`):
* H2 (ce_weight 1.0) concluído: negativo, igual ao H1. `scripts/gemma4/diagnose_metric.py` rodado: o KL cai por calibração (erros ficam menos confiantes), não por mais acertos de argmax.
* Benchmark llama.cpp em 100 prompts sensíveis (`reports/e2e_sens_{A,B}.json`, `reports/analysis_sens.json`): MTP original 0.4476 de aceitação (vs 0.5334 nos limpos); H1 0.4272; H2 0.4246.
* Corpus on-policy sensível gerado pelo Q8_0: `datasets/processed/p2/onpolicy_sens_train_train.npz` (2400 ex., 680.673 tokens, sha256 `6121d11c9e73d8f1d0363a5cbfadfe6f157e766ad23dac12bde6e073ba13ea4b`),
  `onpolicy_sens_val_train.npz` (150 ex., sha256 `e995c7bc44bdc7c89cee7604bda8f387e8061c6c5850df85165711121c049437`; o sufixo `_train` no nome é só convenção do script).
* Mistura pronta: `datasets/processed/p2_sens_mix/{train,val}.npz` (train = on-policy limpo 4173 + sensível 2400 = 6573 ex.; val = 149 limpos + 150 sensíveis). `scripts/gemma4/build_mixture.py` agora aceita `--val` repetido.
* Conjunto de capacidade pronto: `datasets/processed/overfit16/{train,val}.npz` (16 sequências, treino = val) via `scripts/gemma4/make_overfit_set.py`.
* Otimização de carga/velocidade implementada (`training.window_batch`, `stack_windows` em `teacher_forward.py`; testes CPU `tests/gemma4/test_window_batching.py` passam: logits e gradientes iguais ao modo janela-a-janela).
  Medido no modelo real (6 sequências × 8 janelas, passo completo): 2.30 s (legado) → 1.42/1.02/0.83 s (window_batch 2/4/8, checkpointing ligado) → 0.74 s (wb 8, checkpointing desligado).
  `scripts/gemma4/profile_train_step.py` (fase sustentada com temperaturas/utilização) NÃO chegou a rodar: o usuário pediu para não esfriar as GPUs entre testes; as temperaturas são acompanhadas durante os treinos reais.

**Falha encontrada (as GPUs "ociosas" que o usuário notou):** as duas execuções da fila `exp_queue2` (`cap_overfit16` e depois `h5_sens_mix`) terminaram com
`torch.OutOfMemoryError` em cuda:0 (24 GiB; alocação de 1 GiB no backward, já com ~20 GiB alocados) logo após a avaliação baseline. Causa: `gradient_checkpointing: false` + `window_batch: 8`
(configs/exp/common.yaml). Correção aplicada: **checkpointing ligado de novo, window_batch 8 mantido** (0.83 s/passo medido, vs 2.30 s). Ainda NÃO foi validado em treino completo: se o OOM voltar,
reduzir `hardware.target_max_memory` de cuda:0 (ex.: `{0: 14GiB, 1: 22GiB}`) ou `training.window_batch=4`. Os diretórios `runs/cap_overfit16` e `runs/h5_sens_mix` contêm só a avaliação baseline (sem checkpoint) — podem ser reexecutados do zero.

### Retomada (ordem)
1. Docker + GPU (`docker run --rm --gpus=all gemma4-mtp-dev nvidia-smi`); reconferir TDP 200 W; **iniciar a trava térmica no Windows** (ver abaixo) e conferir `thermal/status.json` com `ts` recente.
2. Capacidade (curto, ~300 passos): `scripts/dev/dr_bg.sh cap "uv run python scripts/gemma4/train_mtp.py --config configs/p2.yaml --config configs/exp/common.yaml --tag overfit16 --run-name cap_overfit16 --set training.max_steps=300 --set training.eval_steps=50 --set training.save_steps=300 --set training.learning_rate=1e-4 --set training.eval_sequences=16 > /data/gemma4-12b/exp_cap.log 2>&1"`
3. Mistura sensível+limpa (teste da hipótese dos dados): `scripts/dev/dr_bg.sh h5 "bash scripts/gemma4/run_experiment.sh h5_sens_mix p2_sens_mix > /data/gemma4-12b/exp_h5.log 2>&1"`; depois avaliar em llama.cpp
   (`bench_e2e.py` nos 100 prompts sensíveis e nos 100 limpos + `analyze_e2e.py`) contra o original; comparar `per_domain` da validação (sensível vs limpo).
4. Acompanhar temperaturas (memória/núcleo) e tok/s a cada 10–15 min durante os treinos e registrar em EXPERIMENTS.md (objetivo da otimização: menor temperatura de memória; velocidade é efeito secundário).
5. Pendentes de EXPERIMENTS.md: resultados de capacidade e H5; hipótese H6 (perda orientada a ranking do argmax) e H3/H4 adiadas; slots do llama.cpp na geração (4 → 8–16) a medir.

---

(HISTÓRICO) Pausa solicitada pelo usuário (manutenção do hardware) em 2026-12-08, após o término da rodada de geração on-policy.
Nada abaixo depende de estado em memória: tudo está em disco (`%USERPROFILE%\gemma4-mtp-data\gemma4-12b`) ou no repositório.

## Estado no momento da pausa
* Fase D, pilot 2, **passo 4 de 7 concluído** (geração do corpus on-policy). Passos 5–7 (treinar/medir, validar em llama.cpp, documentar) pendentes.
* Nenhum treino do pilot 2 foi iniciado; nenhum container deve estar em execução (`docker ps` vazio).
* Condição de hardware: TDP das duas RTX 3090 limitado a **200 W** pelo usuário (backplates ~90 °C). Após a manutenção o limite pode ter sido
  redefinido: confirmar com `nvidia-smi --query-gpu=index,power.limit,temperature.gpu --format=csv`. O throughput medido em tok/s depende desse limite
  (registrar sempre na documentação do experimento). O limite do backplate/memória não é legível via NVML (3090) — não é possível um corte automático.
* **Geração concluída (6288 s treino + ~170 s validação), nenhum container ativo.** Resultados medidos:
  `onpolicy_greedy_train.npz` 4173 exemplos, 2.239.825 tokens (999.044 gerados), sha256 `b3238a8bae5315fe677ed59d3b06fc7143ea0a29cbc75fa2da07c034e52bf015`;
  `onpolicy_greedy_val.npz` 149 exemplos, 74.985 tokens (34.489 gerados), sha256 `28ea17966df97be3a20d5acb03167e0a53fced49fefd90effe4a7c6c834f6700`.
* Geração on-policy: `generate_onpolicy.py --config configs/p2.yaml --tag p2 --out-tag p2 --suffix greedy --n-predict 256 --temperature 0 --slots 4 --gpus 0,1`
  (alvo = TrevorJS Q8_0 em llama.cpp, greedy). Saída: `datasets/processed/p2/onpolicy_greedy_{train,val}.npz`. Log: `gen_op.log`.

## Trava térmica (obrigatória antes de qualquer treino/geração/benchmark)
`scripts/dev/thermal_guard.ps1` (Windows) lê a **Memory Temperature (GDDR6X)** das duas GPUs do NVIDIA Inspector (janela de sensores de duas colunas,
OCR do Windows; valida o OCR contra o `nvidia-smi`) e grava `thermal/status.json`. `src/gemma4_mtp/thermal.py` bloqueia treino (`run_training`),
geração on-policy e `bench_e2e.py` quando memória >= 100 °C ou núcleo >= 85 °C, e só retoma com memória <= 92 °C e núcleo <= 78 °C. Falha fechada:
sem guarda, dado velho (>60 s) ou sensor ilegível = pausa. Variáveis: `GEMMA4_THERMAL=off|warn|enforce`, `GEMMA4_THERMAL_MEM_PAUSE_C` etc.
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\dev\thermal_guard.ps1   # deixar rodando; mantém o NVIDIA Inspector (janela de sensores) aberto
```
A janela de sensores do Inspector fica "sempre no topo" (necessário para a captura). Benchmarks de tok/s: pausas térmicas aparecem no log como `[thermal]`.

## Checklist de retomada
1. Docker Desktop iniciado e a GPU visível: `docker run --rm --gpus=all gemma4-mtp-dev nvidia-smi` (a imagem `gemma4-mtp-dev` e os volumes
   `gemma4-mtp-venv`, `gemma4-mtp-hf-cache` devem existir; se não, `docker build` do `.devcontainer/Dockerfile`).
2. Checar o TDP/temperatura (acima). Sem limite de 200 W, monitorar os backplates.
3. Conferir os dados em disco: `datasets/processed/p2/{train,val,test}.npz`, `onpolicy_greedy_{train,val}.npz`,
   `datasets/eval/eval_prompts.json`, `export/gguf*/`, `llama.cpp/` (build 13112), `checkpoints/`, `runs/`.
4. Auxiliares (no repo): `scripts/dev/dr.sh "<cmd>"` (container em primeiro plano com GPU) e `scripts/dev/dr_bg.sh <nome> "<cmd>"` (destacado).
   Eles têm o caminho do projeto fixo; rodar a partir do Git Bash.
5. Retomar no **passo 5**: construir as misturas e rodar os experimentos (abaixo).

## Próximos comandos (passo 5)
```bash
# misturas (CPU, rápido)
scripts/dev/dr.sh "uv run python scripts/gemma4/build_mixture.py --config configs/p2.yaml --out-tag p2_onpol --part p2/onpolicy_greedy_train.npz:1 --val p2/onpolicy_greedy_val.npz"
scripts/dev/dr.sh "uv run python scripts/gemma4/build_mixture.py --config configs/p2.yaml --out-tag p2_offpol --part p2/train.npz:1 --val p2/onpolicy_greedy_val.npz"
scripts/dev/dr.sh "uv run python scripts/gemma4/build_mixture.py --config configs/p2.yaml --out-tag p2_mix --part p2/train.npz:1 --part p2/onpolicy_greedy_train.npz:3 --val p2/onpolicy_greedy_val.npz"
# treino + export GGUF de cada hipótese (cada um ~600 passos; usar dr_bg.sh para rodar destacado)
scripts/dev/dr_bg.sh exp_h1_onpol "bash scripts/gemma4/run_experiment.sh h1_onpol p2_onpol"
# H2: ce_weight 1.0 -> acrescentar `--set training.ce_weight=1.0`; H3: `--set training.learning_rate=1e-4` / `5e-6`
```
Hipóteses planejadas: H1 on-policy vs off-policy vs mistura; H2 peso do CE (1.0 vs 0.1); H3 learning rate (1e-4, 5e-6 vs 2e-5); efeito de múltiplas posições
por sequência; pesos de horizonte/temperatura do professor. Cada uma deve ser avaliada na validação (accepted_len vs argmax do professor e accepted_len_data)
e, para as melhores, no llama.cpp com `bench_e2e.py` + `analyze_e2e.py` sobre os 100 prompts de `datasets/eval/eval_prompts.json`
(referência do original: aceitação 0.5334, speedup 2.045 vs. sem MTP).

## Pendências abertas (não esquecer)
* Experimento-controle da equivalência greedy no llama.cpp (base com outro `-b/-ub` vs padrão; divergência por prompt): só 31–32/100 saídas com MTP idênticas ao sem-MTP.
* Baseline HauhauCS (repo desconhecido) e alvo BF16 no llama.cpp; validação com amostragem (não greedy); run de produção.
* Criar `docs/EXPERIMENTS.md` em formato de artigo (hipóteses, método, dados, IC) — incluir o resultado negativo do pilot 1 (corpus sem chat/código por bug de tokenização, já corrigido).
* Documentação/testes específicos do Gemma 4 agora em `docs/gemma4/` e `tests/gemma4/` (comuns em `tests/common/`). `uv.lock` versionado.

## Experimentos do pilot 2 (log vivo; detalhes finais irão para EXPERIMENTS.md)
* **H1 (on-policy, KL+0.1·CE, lr 2e-5, 600 passos) — CONCLUÍDO, resultado negativo:** val accepted_len (teacher-forced, argmax do alvo) original 2.411 → 2.30/2.30/2.25/2.29/2.31 nos passos 100–600;
  KL e CE caem monotonicamente (loss 1.21 → 0.83) mas top-1 fica ~0.80/0.75/0.74/0.71 (original 0.81/0.77/0.76/0.73). Melhor checkpoint = passo 0 (original). Run: `runs/h1_onpol`, GGUF em `export/h1_onpol`.
* Fila em andamento (container `exp_queue`, logs `exp_h2.log`/`exp_h3.log`/`exp_h4.log`): H2 `h2_onpol_ce1` (ce_weight 1.0), H3 `h3_onpol_ce1_lr1e4` (ce 1.0, lr 1e-4), H4 `h4_mix_ce1` (mistura p2_mix, ce 1.0). Se a máquina reiniciar: rodar de novo apenas as que não têm `runs/<nome>/last`.
