# Documentação

Estrutura pensada para reaproveitar o mesmo ambiente (Docker, dados, scripts comuns) em outros MTPs:

* `docs/<modelo>/` — documentação e relatórios de um modelo. Hoje: [`gemma4/`](gemma4/) (MTP do Gemma 4 12B) e [`qwen4/`](qwen4/) (testes de MTP do Qwen4 35B).
* `scripts/<modelo>/` — scripts específicos (`scripts/gemma4/`, `scripts/qwen4/`). O código Python do Gemma 4 (`src/gemma4_mtp/`) e `configs/` são anteriores a essa convenção.
* `tests/common/` — testes independentes do modelo (perda, dados, checkpoints). `tests/<modelo>/` — testes específicos (`tests/gemma4/`, `tests/qwen4/`).
* Dados fora do Git, um subdiretório por modelo: `%USERPROFILE%\gemma4-mtp-data\gemma4-12b` e `...\qwen4-35b` (o nome da pasta raiz é histórico).
* Ambiente (`.devcontainer/`) e utilitários em `scripts/dev/` são comuns a todos os modelos.
