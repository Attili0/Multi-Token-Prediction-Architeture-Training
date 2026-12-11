# Progress — Gemma 4 12B MTP adaptation

Last updated: 2026-12-10. A phase is "done" only with passing tests and recorded evidence (CLAUDE.md §8).

## Final status (2026-12-10) — development closed by the user
The full account, with figures and reproduction commands, is in [RELATORIO.md](RELATORIO.md). The sections below this one are
the historical log of 2026-12-08 and are superseded where they differ.

| Completion criterion (CLAUDE.md §8) | Status | Evidence |
|---|---|---|
| 1. Adapted MTP loads with TrevorJS Q8_0 in llama.cpp | met | H9, `reports/e2e_h9_{clean,sens}.json` |
| 2. Real speculative decoding runs | met | same |
| 3. Correctness tests pass | met for greedy: 40/40 pytest (2026-12-10); greedy divergence explained by numerics (EXPERIMENTS.md §7.12). Sampling not validated | `reports/divergence_clean.json` |
| 4. Speedup demonstrated | met: llama.cpp 2.14x (clean) / 2.00x (sensitive), vLLM 2.30x / 2.07x vs no MTP; small gain over the original MTP | RELATORIO.md §5 |
| 5. Reproducible commands | documented, not re-executed end to end | RELATORIO.md §9 |

Not done: non-greedy sampling validation, HauhauCS baseline, long-context benchmarks, ranking-aware loss.

## Directive changes vs. `gemma4_mtp_training.md`
| Spec says | Now | Reason |
|---|---|---|
| WSL2 + ext4 `/mnt/aegis_models` | Windows host dir `%USERPROFILE%\gemma4-mtp-data` bind-mounted to `/data` in the Docker Desktop container | User directive (2026-12-08): everything on Windows; WSL disregarded |
| Reuse existing downloads | Everything downloaded from scratch, SHA256-verified against the Hub | User directive |
| Assistant trained in BF16 | FP32 master weights + BF16 autocast; export BF16 | BF16 params drop small updates at lr≈1e-5 |

## Upstream references (recorded 2026-12-08)
* transformers `main` @ `5cae48904109d566abca842923786e7fd63fd16c`; pinned release `5.27.0` (PyPI latest at audit time).
* llama.cpp `master` @ `0a59041a37667478c8dd35f5b37ed264455372ef` (build commit is re-recorded by `scripts/gemma4/build_llama_cpp.sh`).
* `google/gemma-4-12B-it-assistant` @ `3b0b0a4a3b31b5556516329227fb55f275c23c9f`; `TrevorJS/gemma-4-12B-it-uncensored` @ `159eb7a8a04efb31ed43887e4732ff3edccff8ac`; `TrevorJS/...-GGUF` @ `d878d412b001a720b9a62eaac432d00aac9d1b4f` (Q8_0 sha256 `78961ceeca5854a164e3bc4a62a02a241a19f41935a49765934752c6cac95ff2`).
  Authoritative values are written by `download_models.py` to `datasets/manifests/model_revisions.json`.

## Findings from reading the upstream code (Phase A, static)
* Assistant `forward` requires `inputs_embeds`, `shared_kv_states`; builds its own bidirectional/flipped-SWA masks (`create_attention_masks`) — we never build masks ourselves.
* **Measured contract (supersedes spec §3.3/§7.4 off-by-one).** For prompt length P and newest sampled token x_P, the first draft call uses `embed(x_P)` (not the last prompt token), `hidden_states[-1]` at position P-1, KV length P and `position_ids=[[P]]`. Verified argument-for-argument against the official generator on tiny models (unit test) and on the real checkpoints (max abs error 0.0). Training alignment follows this contract.
* Official generator (older reading, see above): `position_ids = [[len(input_ids)-1]]`, hidden = `hidden_states[-1]`, KV cropped `[:, :, :current_length, :]`, feedback = assistant `last_hidden_state` (already `post_projection`ed).
* Target text config has `num_kv_shared_layers=0`; `kv_sharing_modes` marks the last layer of each type as `"store"` → producers 46 (sliding) and 47 (full) for the 48-layer layout, discovered at runtime.
* Assistant config in the checkpoint: hidden 1024, 4 layers (3 sliding + 1 full), `use_ordered_embeddings=false`, `backbone_hidden_size=3840`, `num_kv_shared_layers=4`. Checkpoint has 422,856,964 params (spec says ≈400M).
* Target applies `final_logit_softcapping=30.0`; the assistant has none. KL is computed against the softcapped target logits (what the verifier actually uses).
* `generation_config.json` of the assistant: `num_assistant_tokens=6`, top_k 64, top_p 0.95, `suppress_tokens=[258883,258882]`.

## Pre-existing environment finding (informational)
The previously existing Q8_0 GGUF on the WSL disk failed SHA256 verification (incomplete aria2 download). Per directive it is not used; a fresh verified download replaces it.

## Phase status
| Phase | Status | Evidence |
|---|---|---|
| A — audit/environment | done (static + real checkpoints) | `reports/architecture_audit.json` ok=True: KV producers 46/47, tokenizer 262144 identical, SHA256 of all weights verified vs Hub |
| B — inference compatibility | **passed on real checkpoints** | `reports/phase_b_real.json` (scripts/gemma4/verify_phase_b.py): BF16 runtime on both GPUs, KV shapes validated, inputs_embeds/logits error 0.0 vs official generator, greedy output identical with/without assistant; original assistant acceptance 0.61–0.67 (2 prompts, draft len 3, HF path — a smoke figure, not a benchmark) |
| C — baselines | partially done (llama.cpp Q8_0 target) | `reports/bench_llamacpp_*.json`; HauhauCS MTP and BF16-target llama.cpp baseline not run (repo id unknown / not attempted) |
| D — dataset/training | pilot done (1.23M train tokens, 800 steps, early-stopped) | `runs/pilot/`, `datasets/manifests/`; smoke (100 steps) also run; production run NOT done |
| E — export/validation | export done; llama.cpp validation done for the pilot only | `export/gguf/*adapted*{BF16,Q8_0}.gguf`, llama.cpp loads it with TrevorJS Q8_0 and speculative decoding runs |

## Test results
* `pytest` (container, CPU, tiny models): 23 passed, 4 deselected (models/gpu/llamacpp markers).
* `pytest -m models` (real checkpoints): 2 passed.
* `scripts/gemma4/verify_phase_b.py` (real target across 2 GPUs + assistant): ok=True.
* Download note: Kaspersky intercepts TLS to huggingface.co intermittently; downloads use 1 worker + retry + system CA bundle, certificate verification never disabled. A Kaspersky exclusion for Docker would remove the issue.

## Benchmarks (all measured; llama.cpp 0a59041 build 13112, target = TrevorJS Q8_0, greedy, draft n_max=4, -fa on, 2x RTX 3090)
Prompts: raw test-split text windows (not chat), 256-token prompt, 128 new tokens, 30 distinct prompts, 2 warm-up, 1 repeat each.
| variant | tok/s median (stdev) | draft acceptance | speedup vs no-MTP |
|---|---|---|---|
| no MTP | 52.7 (0.5) | – | 1.00 |
| Google original assistant (my conversion, Q8_0) | 80.1 (10.8) | 0.557 | 1.52 |
| pilot-adapted assistant (Q8_0) | 77.8 (12.1) | 0.555 | 1.48 |
Earlier 512-token run (6 distinct prompts x 5 repeats): base 52.4, Unsloth Q8_0 MTP 73.7 (acc 0.554), my conversion of the original gives the identical acceptance 0.554, pilot-adapted Q8_0 64.0 (acc 0.489), adapted BF16 GGUF 60.9 (acc 0.486). That comparison had only 6 distinct prompts; the 30-prompt run above supersedes it. **Conclusion: the pilot adaptation shows no measurable gain in llama.cpp (parity with the original).**
HF path (8 prompts, BF16, draft 4): acceptance original 0.464 -> adapted 0.540, mean accepted/cycle 1.86 -> 2.16; teacher-forced val KL roughly halved (6.30 -> 2.70 loss). This did not transfer to the llama.cpp run; n is small in both, so no claim of improvement is made.
Not yet measured: TTFT/ITL variability per context length, other draft horizons, BF16 target in llama.cpp, long contexts, chat-format prompts, sampling (non-greedy).

## Investigation: HF gain vs llama.cpp parity (`scripts/gemma4/compare_hf_same_prompts.py`, `reports/hf_same_prompts.json`)
Same 30 prompts as the llama.cpp run, HF path, BF16 target, draft 4, 128 new tokens: original acceptance 0.4705 (1.88 acc/cycle), adapted 0.4791 (1.92). Paired bootstrap over prompts: delta +0.009, 95% CI [-0.024, +0.042]; adapted better on 9 prompts, worse on 15. **The earlier HF gain (0.464 -> 0.540, 8 prompts) was sampling noise; there is no HF-vs-llama.cpp contract discrepancy, both paths show parity.** HF acceptance (0.47) is lower than llama.cpp Q8_0 (0.556); not explained (different target numerics: BF16 vs Q8_0, BF16 shape noise).
Open hypothesis (untested): the pilot lowered KL mostly by fixing calibration/logit scale (assistant has no softcap, target caps at 30) rather than top-1 agreement, which is all greedy acceptance depends on. Teacher-forced val top-1 moved only 0.39 -> 0.47 on ~60 positions per horizon. Candidates: top-1/CE-weighted loss or temperature on the teacher, more and chat/code data, a val set with enough positions to detect +2pt.

## Greedy equivalence findings
* Tiny FP32 models: speculative output == plain output (tests).
* Real BF16 target in HF: spec vs plain identical on only 3/8 prompts for BOTH original and adapted assistants. Controls (`scripts/gemma4/diagnose_cache_vs_full.py`, `diagnose_forward_stability.py`) show the BF16 target is shape-dependent without any assistant: same prefix inside a longer sequence changes logits by mean 0.15-0.5, max ~2; plain cached decode disagrees with a full forward in 8/8 prompts. So BF16 bit-exact greedy equivalence cannot be demonstrated on real weights; it is covered by FP32 tiny-model tests only.
* llama.cpp: spec output differs from plain output for the spec variants (`greedy_identical_to_baseline=false`); not yet analysed per prompt (could be Q8_0/CUDA batch-shape numerics as above, but this is unverified). OPEN.

## Known limitations / open items
* Production-scale training not run; pilot data = 1.23M tokens of mostly raw text (requested 3M, not investigated why fewer), val split has no chat/code domain (only en_web/en_wiki/pt).
* Original assistant's teacher-forced KL vs softcapped target logits is large (assistant has no softcap, target uses 30); cause not isolated.
* Converter: llama.cpp now keeps converters in `conversion/*.py`; `converter_supports_assistant` was fixed to search them (arch `Gemma4UnifiedAssistantForCausalLM`, conversion/gemma.py).
* Fixed during pilot: `logits_to_keep` tensors break on 2-GPU split (now a slice); checkpoints are per run name.
* HauhauCS QAT MTP baseline: repo id not specified in the spec; add to `models.*` once identified.
* Eval prompt sets for math/reasoning, JSON/tool-style and long context (spec §10.6) need dataset decisions beyond the training mix.
* NVLink active status unverified (host `nvidia-smi nvlink -s` showed inactive links); multi-GPU placement is explicit and measured, never assumed pooled.

## Pilot 2 — estado em 2026-12-08 (pausa para manutenção do hardware)
Corpus on-policy (alvo TrevorJS Q8_0, llama.cpp, greedy, 256 tokens): train 4173 exemplos / 2,24 M tokens; val 149 exemplos / 75 k tokens (hashes em `docs/gemma4/RESUME.md`).
Trainer multi-posição (`train_step_multi`, `SequenceSampler`) e utilidades (`build_mixture.py`, `run_experiment.sh`, 100 prompts de avaliação) implementados; treinos do pilot 2 ainda NÃO executados.
GPUs operadas com TDP 200 W durante a geração (condição a registrar nos benchmarks). Retomada: ver `docs/gemma4/RESUME.md`.
