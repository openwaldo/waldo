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

Select `cpu` or `cuda` on Linux ARM64 or AMD64. Each lock is universal: it lists
the wheels for both architectures and WALDO installs the ones matching the host.
Both locks pin Python 3.12.3, PyTorch 2.10.0 and Transformers 5.3.0; CUDA uses
the cu128 wheels. Regenerate each lock with the command in its header.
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

## Pinned Qwen3 tokenizer

The byte codec remains the default. For the Qwen3 tokenizer, explicitly run
`python3 qwen3_hf/qwen_tokenizer/setup.py` from this directory before training.
The script verifies the locked sizes and SHA-256 values, then atomically places
files under the operator account's `.cache/waldo-qwen3-tokenizer/sha256` directory
(outside the checkout). Each host needs setup. Runtime uses the account database
home, because WALDO gives applications a private scratch HOME. No environment
variable, cache path, network fallback or automatic setup enters the compose.
A corrupt entry fails closed; remove that entry explicitly before repeating setup.

Pin tokenizer source path `examples/trainers/qwen3-hf/qwen3_hf/qwen_tokenizer`
at the same repository/commit as the trainer. Supply this configuration:

```yaml
configuration:
  tokenizer.json: aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
  tokenizer_config.json: d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101
```

Set architecture `vocab_size: 151936`, `pad_token_id: 151643`,
`bos_token_id: 151643`, and `eos_token_id: 151645`. The model has 151,936 embedding
rows; the pinned codec defines 151,669 IDs (0–151668). Remaining rows are padding,
not additional tokenizer entries. BOS follows Qwen3's model configuration
(endoftext); the codec itself never inserts BOS/EOS. WALDO owns those boundaries.
Local Rust tokenizer loading executes no remote code. Asset hashes and static
facts enter identity; machine cache locations do not. Published Hugging Face
exports carry the exact verified assets, including upstream metadata. No chat
template is applied by this codec. See the asset directory's LICENSE and NOTICE.

Optional trainer parameters are `precision: bf16` (CUDA BF16 autocast with FP32
master weights and optimizer), `lr_schedule: cosine`, and `warmup_steps: N`.
Defaults remain float32, constant learning rate and zero warmup. Warmup applies
linear rates `(completed_steps + 1) / N`; cosine runs from full rate at its first
step to zero at its last step when at least two decay steps remain. The schedule
is computed from WALDO's committed step and total budget, including on resume.
BF16 is refused on unsupported devices; evaluation uses the same precision.
