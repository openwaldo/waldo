# Writing an external trainer

Start with [the protocol](EXTERNAL-TRAINER-PROTOCOL.md) and the
[Qwen3 reference](../examples/trainers/qwen3-hf/README.md). A trainer owns the
architecture, optimizer and numerical implementation. WALDO owns the data,
selection, ordering, masks, budgets, held-out set and resume position.

1. Declare a module or script, `resolve`, `train`, `evaluate`, objectives,
   launch profiles, output profile and named wheel-only Python locks in
   `waldo-trainer.yaml`. Commit self-contained architecture and parameter
   JSON Schemas. Validation must work without importing your application.
2. Resolve every recipe default under `parameters.external_trainer_parameters`.
   Return identical parameters for every supported world shape. Return physical
   micro-batch and accumulation choices separately in `batch`; their product
   with world size must equal WALDO's `data.batch_size`.
3. Consume only WALDO's token frames. Normalize accumulated loss by the actual
   supervised targets across the global batch, including masked padding and
   uneven rank masks. Count consumption from the supplied corpus ledger, not
   from tensor shapes. Keep stdout exclusively for protocol frames.
4. Save model, optimizer, scheduler (if any), per-rank RNG and evaluation/selection
   history at optimizer-step boundaries. Declare every recovery file; WALDO
   verifies and copies it before acknowledging progress. Resume only from the
   supplied paths, load private PyTorch state with `weights_only=True`, and
   consume the already-positioned stream without skipping it again.
5. Evaluate the pinned held-out frames, reporting NLL sums, target counts and
   byte counts. Preserve the best candidate across interruptions; obey `final`
   selection when requested. Reload the published weights and report their
   evaluation. Implement step-zero `evaluate` without creating training state.
6. Publish one `model.safetensors` and only JSON configuration/tokenizer assets.
   `huggingface` promises `AutoModelForCausalLM.from_pretrained` works without
   remote code. Completion requires `config.json` with a non-empty string
   `model_type` and `tokenizer.json`, and rejects remote-code hooks. Go checks
   these structural requirements; actual loading is proven only by the reference
   trainer E2E. `safetensors` makes no loader promise. No pickle is public.

An optional tokenizer app implements `serve`, `encode` and `decode`, sharing the
trainer environment by default. Its static vocabulary and special IDs must
match the architecture. WALDO adds BOS/EOS and padding. Large tokenizer assets
belong outside Git: pin their hashes in configuration and verify before the
handshake. The reference byte codec needs no external asset.

Qualify interruption/resume against a fresh uninterrupted run, initialization
from another stage/model, evaluation-only, both supported exports, and every
advertised launch profile. Report framework, interpreter, device, precision and
world shape with the results. Byte-identical resume is a claim only for the
configurations actually tested, not a guarantee for arbitrary devices.

Checks catch faulty trainers, not malicious programs executing as the operator.
Read-only source and environment allowlisting are not a sandbox; hashes prove
which bytes were used, not that a trainer honestly computed the reported result.
