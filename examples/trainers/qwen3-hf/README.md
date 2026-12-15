# Qwen3 reference trainer

This application trains a small Hugging Face Qwen3 causal LM from WALDO token
streams. It uses FP32 AdamW, constant learning rate, eager attention and one
sequence per rank per micro-batch. Accumulation fills WALDO's global batch.
Both causal-language-modeling and assistant-response-modeling honor supplied
loss masks. The byte tokenizer has 259 IDs (PAD 0, BOS 1, EOS 2, bytes + 3),
shares the trainer environment, and needs no committed tokenizer asset.

`waldo-trainer.yaml` and the three static schema files define the application.
There is no probe. `resolve` preserves the recipe across world shapes; `train`
uses single-process CPU/CUDA or torchrun/NCCL; `evaluate` scores supplied weights.
Checkpoints retain optimizer, per-rank RNG, consumption and selection history.
Published Safetensors/configuration load with `AutoModelForCausalLM` without
remote code. Generated Hugging Face tokenizer assets encode the same bytes. Special IDs
are reserved by WALDO/model configuration; literal special-token spellings
remain ordinary text, and the codec adds no special tokens automatically.

Select `cpu` or `cuda` on Linux ARM64; `cpu-amd64` or `cuda-amd64` on Linux AMD64.
All four locks pin Python 3.12.3, PyTorch 2.10.0 and Transformers 5.3.0; CUDA
uses the cu128 wheels. Regenerate each lock with the command in its header.
Set `WALDO_APPLICATION_PYTHON` to a Python 3.12.3 interpreter with pip and venv;
WALDO installs and verifies the named lock itself.

A compose uses schema 1 and pins this directory by HTTPS repository, full Git
commit and path. Declare the same source under `tokenizer` with
`configuration: {}`. The architecture schema supplies a tiny default Qwen3;
use `vocab_size: 259`. Stages use native `batch_size`, `sequence_length`, budgets,
seeds and evaluation controls, placing only optimizer settings under
`parameters.external_trainer_parameters`. See the maintained
[compose contract](../../../docs/MODEL-COMPOSE.md) and
[trainer-writing guide](../../../docs/WRITING-EXTERNAL-TRAINERS.md).

The PoC TinyStories composes are not directly reusable: their tokenizer,
architecture, trainer protocol and environment pins describe the old model.
Re-pinning those files alone would falsely imply the same experiment. A new
TinyStories experiment must explicitly select its tokenizer and architecture
and resolve fresh corpus/model identities; the old branch remains historical
reference.
