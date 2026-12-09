# RESUME — como retomar o fluxo após o reinício da máquina

Pausa solicitada pelo usuário (manutenção do hardware) em 2026-12-08, após o término da rodada de geração on-policy.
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
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\dev	hermal_guard.ps1   # deixar rodando; mantém o NVIDIA Inspector (janela de sensores) aberto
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
scripts/dev/dr.sh "uv run python scripts/build_mixture.py --config configs/p2.yaml --out-tag p2_onpol --part p2/onpolicy_greedy_train.npz:1 --val p2/onpolicy_greedy_val.npz"
scripts/dev/dr.sh "uv run python scripts/build_mixture.py --config configs/p2.yaml --out-tag p2_offpol --part p2/train.npz:1 --val p2/onpolicy_greedy_val.npz"
scripts/dev/dr.sh "uv run python scripts/build_mixture.py --config configs/p2.yaml --out-tag p2_mix --part p2/train.npz:1 --part p2/onpolicy_greedy_train.npz:3 --val p2/onpolicy_greedy_val.npz"
# treino + export GGUF de cada hipótese (cada um ~600 passos; usar dr_bg.sh para rodar destacado)
scripts/dev/dr_bg.sh exp_h1_onpol "bash scripts/run_experiment.sh h1_onpol p2_onpol"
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
