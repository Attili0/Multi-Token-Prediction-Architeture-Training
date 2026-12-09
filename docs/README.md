# Documentação

Estrutura pensada para reaproveitar o mesmo ambiente (Docker, dados, scripts comuns) em outros MTPs:

* `docs/<modelo>/` — documentação específica de um MTP (progresso, retomada, experimentos). Hoje: [`gemma4/`](gemma4/) (MTP do Gemma 4 12B).
* `tests/common/` — testes independentes do modelo (perda, dados, checkpoints). `tests/<modelo>/` — testes específicos (hoje `tests/gemma4/`).
* Ambiente (`.devcontainer/`), dados em `%USERPROFILE%\gemma4-mtp-data` e utilitários em `scripts/dev/` são comuns a todos os MTPs.
