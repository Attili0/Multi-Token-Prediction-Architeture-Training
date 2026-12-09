# Project Instructions — Gemma 4 12B MTP Adaptation

## 1. Mandatory Project Specification

The file `gemma4_mtp_training.md` is the primary technical specification for this project.

**Before implementing or modifying any code, you MUST read the entire `gemma4_mtp_training.md` file.**

It describes the project objectives, model architecture, checkpoint sources, training methodology, hardware constraints, datasets, validation procedures, GGUF export and performance benchmarks.

Rules:

- Treat `gemma4_mtp_training.md` as the authoritative project specification.
- Do not assume that information from previous conversations or external model documentation is available.
- Inspect the actual downloaded checkpoints, configurations, tensor names and current upstream implementations before making architectural decisions.
- If the specification conflicts with the actual checkpoint architecture or current upstream implementation, investigate the discrepancy, document it and propose a correction. Never silently implement an incompatible interpretation.
- Keep this `CLAUDE.md` concise. Detailed implementation procedures belong in `gemma4_mtp_training.md` and the project's technical documentation.

## 2. Non-Negotiable Architectural Constraints

The project adapts the Gemma 4 12B MTP assistant to the TrevorJS uncensored checkpoint.

The intended model combination is:

- **Target model:** `TrevorJS/gemma-4-12B-it-uncensored`
- **Target inference quantization:** `Q8_0` GGUF
- **Initial MTP checkpoint:** `google/gemma-4-12B-it-assistant`
- **MTP architecture:** `Gemma4UnifiedAssistant`
- **Inference backend:** `llama.cpp` with Gemma 4 MTP support.

The following constraints are mandatory:

1. Never fine-tune, modify or replace the 12B parameters of the TrevorJS target model. The target model must remain frozen.
2. Only the auxiliary MTP assistant is trainable.
3. Use the official Google BF16 assistant checkpoint as the primary training initialization.
4. GGUF MTP files from Unsloth or HauhauCS may be used as inference baselines, but must not replace the editable BF16 training checkpoint.
5. The final MTP must be adapted to the internal representations produced by the TrevorJS model, not merely to the original Google Gemma 4 checkpoint.
6. The production target is TrevorJS Q8_0 GGUF. A model trained against the BF16 checkpoint must still be explicitly validated against Q8_0 inference.
7. Never assume that matching tensor shapes alone proves MTP compatibility.

## 3. Gemma 4 Architecture Requirements

Gemma 4 MTP is not a generic speculative decoder.

The implementation MUST respect the actual `Gemma4UnifiedAssistant` architecture and its inference contract.

In particular:

- The assistant uses shared KV states from the target model.
- It uses query-only attention and does not independently reproduce all target-model K/V projections.
- The target model provides the required sliding-attention and global-attention KV states.
- The assistant receives the target model's final hidden state and the corresponding target-model token embedding.
- The assistant uses its own projected hidden state as feedback during successive drafting steps.

**Never implement MTP using assumptions from EAGLE, Medusa, ordinary draft models or generic speculative decoding trainers without proving compatibility with Gemma 4.**

Important implementation rules:

- Read the actual model and assistant `config.json` files.
- Discover KV source layers from the actual layer configuration. Do not hardcode layer indices.
- Validate tensor dimensions, attention types, position IDs, masks and KV cache shapes.
- Reproduce the official Hugging Face assistant inference path before implementing training.
- Preserve the exact feedback behavior used during real MTP drafting.
- Never substitute future target-model hidden states into recursive assistant drafting if the actual inference path uses the assistant's own previous projected hidden state.
- Prevent future-token leakage in every training example.

The shared KV interface is a critical architectural dependency. Incorrect KV selection or alignment invalidates training results even when the code executes without errors.

## 4. Mandatory Development Order

Development MUST follow these phases:

### Phase A — Architecture and Environment Audit

Before training:

- Read the complete project specification.
- Inspect current Hugging Face checkpoints and upstream source code.
- Verify the exact Transformers implementation of the Gemma 4 target model and assistant.
- Verify the current `llama.cpp` MTP implementation.
- Record library versions and upstream commit hashes.
- Verify that the available hardware supports the selected precision and execution strategy.
- Create a reproducible environment and dependency lockfile.

### Phase B — Inference Compatibility

Implement the target-model/assistant integration first.

Before training, prove that:

- The target model loads correctly.
- The assistant loads correctly.
- Shared KV states are extracted correctly.
- The assistant receives correctly aligned embeddings, hidden states and KV caches.
- Recursive MTP drafting follows the official inference behavior.
- Tensor shapes, dtypes, masks and position IDs are correct.
- The assistant can generate draft tokens without runtime errors.

Create automated unit and integration tests for these conditions.

**Do not begin MTP training until this phase passes.**

### Phase C — Baseline Measurements

Implement and benchmark:

1. TrevorJS Q8_0 without MTP.
2. TrevorJS Q8_0 with the original Unsloth MTP.
3. TrevorJS Q8_0 with the original HauhauCS MTP, if technically loadable.
4. TrevorJS BF16 with the original assistant, where hardware permits.

Record actual performance, acceptance rates and memory consumption.

### Phase D — Dataset and Training Pipeline

Implement the complete dataset download, preparation, provenance tracking and training pipeline described in `gemma4_mtp_training.md`.

Requirements:

- Keep dataset sources, versions, licenses and hashes.
- Make preprocessing deterministic and reproducible.
- Separate training, validation and test data.
- Prevent train/test contamination.
- Generate target-model activations and shared KV states using the frozen TrevorJS model.
- Train only the assistant.
- Save regular checkpoints and training metadata.
- Monitor training and validation losses.
- Detect NaN, Inf, divergence and unexpected memory growth.

Start with a small pilot run. Do not launch a long training job before validating the loss, gradients and checkpoint save/load cycle.

### Phase E — Export and Production Validation

After training:

- Export the adapted assistant to Safetensors.
- Convert it to GGUF using a compatible implementation.
- Load the result alongside TrevorJS Q8_0 in the target `llama.cpp` version.
- Test real speculative decoding.
- Verify that the verifier preserves the target model's output distribution.
- Compare performance against every baseline.
- Document all compatibility limitations.

A successful training loss is NOT sufficient evidence of a functional MTP.

## 5. Hardware and Precision Constraints

The reference environment contains:

- 2 × NVIDIA RTX 3090, 24 GB VRAM each.
- 128 GB system RAM.
- NVLink between the GPUs (not confirmed active: `nvidia-smi nvlink -s` reported inactive links on the host).
- **Windows 11 host. All development happens on Windows; WSL is NOT used** (no WSL paths, no WSL-hosted storage).
- Execution (inference, training, tests, llama.cpp builds) runs inside the Docker Desktop devcontainer (`.devcontainer/`, GPU via `--gpus=all`).
- Models, datasets, runs and exports live on the Windows host in `%USERPROFILE%\gemma4-mtp-data` (outside the OneDrive-synced project folder), bind-mounted at `/data` and exposed as `GEMMA4_MTP_ROOT=/data/gemma4-12b`.
- All checkpoints and datasets are downloaded from scratch by the project scripts; no pre-existing files are trusted or reused.

Important:

- Two RTX 3090 GPUs do not automatically form a unified 48 GB GPU.
- Explicitly configure and validate multi-GPU placement.
- Monitor VRAM utilization independently for each GPU.
- Do not assume that NVLink automatically enables memory pooling.
- Prefer BF16 for the frozen teacher and trainable assistant when correctly supported by the installed software.
- Verify BF16 support through actual runtime tests.
- Use FP32 loss calculations where appropriate for numerical stability.
- If BF16 is not correctly supported, evaluate FP16 with FP32 loss and document the change.
- Do not use FP8 or NVFP4 as native Tensor Core execution formats on RTX 3090.
- Do not assume that disk checkpoint size equals runtime VRAM consumption.

Never delete, overwrite or relocate existing model checkpoints without verifying their identity and obtaining explicit approval.

## 6. Correctness and Performance Requirements

The final system must demonstrate both functional correctness and measurable acceleration.

At minimum, benchmark:

- Greedy decoding without MTP.
- Greedy decoding with original MTP.
- Greedy decoding with adapted MTP.
- Speculative token acceptance rate.
- Mean accepted tokens per drafting cycle.
- Tokens per second.
- Time to first token.
- Inter-token latency.
- Peak VRAM per GPU.
- Throughput at different prompt lengths and output lengths.

Use identical prompts, model settings, context limits and hardware conditions for comparisons.

Include warm-up runs and repeated measurements. Report mean and variability rather than relying on a single benchmark.

A critical correctness invariant:

**The MTP assistant must not change the intended output distribution of the frozen target model.** The target model remains the verifier and must correctly accept, reject and correct draft tokens.

Validate deterministic greedy outputs against the target model without MTP. For sampling, verify the speculative sampling implementation and its distribution-preservation behavior.

Do not describe a model as faster merely because its draft generation is faster. Measure end-to-end generation speed.

## 7. Engineering and Reproducibility Rules

- Use modular Python code with explicit configuration files.
- Keep model paths, dataset paths, training parameters and hardware placement configurable.
- Avoid hardcoded Hugging Face cache paths.
- Use environment variables for authentication tokens. Never write credentials into source files.
- Pin dependencies and record the exact upstream revisions used.
- Provide clear logging, exception handling and checkpoint recovery.
- Use type annotations and docstrings for non-trivial interfaces.
- Write unit tests before relying on complex training runs.
- Keep generated checkpoints, datasets and large model artifacts outside the Git repository unless explicitly required.
- Never silently skip failed tests.
- Never report a benchmark result that was not actually measured.

## 8. Progress Reporting and Completion Criteria

Maintain a project progress document containing:

- Implemented components.
- Completed and pending phases.
- Architectural decisions.
- Checkpoint and dataset provenance.
- Known limitations.
- Test results.
- Benchmark results.
- Exact commands required to reproduce the results.

Do not mark a phase as complete based only on code being written. Require passing tests and recorded evidence.

The project is complete only when:

1. The adapted MTP loads with TrevorJS Q8_0 in `llama.cpp`.
2. Real speculative decoding executes successfully.
3. Correctness tests pass.
4. Performance benchmarks demonstrate the actual speedup or establish that adaptation did not produce a worthwhile acceleration.
5. All training and export steps are reproducible from documented commands.

**Priority order: architectural correctness → output correctness → reproducibility → performance optimization.**
