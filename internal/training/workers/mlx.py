# Copyright (c) 2026 OpenWALDO Project contributors
# Copyright (c) 2026 CtrlIQ, Inc.
# Copyright (c) 2026 Gregory M. Kurtzer
# SPDX-License-Identifier: Apache-2.0

import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import sys
import time
import traceback

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten


PROTOCOL_SCHEMA = 1
WORKER_REVISION = "builtin-mlx-worker-schema-1-r19"


class ArtifactIntegrityError(ValueError):
    pass


class NumericalIntegrityError(ValueError):
    pass


def emit(kind, **payload):
    frame = {"kind": kind, "schema": PROTOCOL_SCHEMA}
    frame.update(payload)
    print(json.dumps(frame, separators=(",", ":")), flush=True)


# Rates cover the window since training (re)started, not the whole run: a resume restores absolute
# step and token counts while the clock restarts, so dividing them by time since launch overstates both.
def progress_estimate(step, target_steps, window_steps, window_tokens, window_seconds):
    seconds = max(window_seconds, 1e-9)
    throughput = window_tokens / seconds
    if window_steps <= 0:
        return throughput, 0
    return throughput, int(max(0.0, (target_steps - step) * seconds / window_steps))


class RateWindow:
    """The window progress_estimate measures. A fresh run measures from launch. After a resume it opens once
    the first step after replay has finished, so that step's one-time start-up cost stays out of the rate."""

    def __init__(self, now):
        self.started = now
        self.step = 0
        self.tokens = 0
        self.pending = False

    def restart(self):
        self.pending = True

    def estimate(self, step, target_steps, tokens, now):
        if self.pending:
            self.pending = False
            self.started, self.step, self.tokens = now, step, tokens
        return progress_estimate(step, target_steps, step - self.step, tokens - self.tokens, now - self.started)


# WALDO_GPU_THROTTLE=0.25 caps training steps, optimizer updates, and held-out scoring to ~25% of
# wall-clock time, as the MLX chat worker does generation; the GPU alternates between full speed and idle.
def read_gpu_throttle():
    try:
        value = float(os.environ.get("WALDO_GPU_THROTTLE") or 1)
    except ValueError:
        value = math.nan
    if not 0.01 <= value <= 1:
        emit("event", event={"kind": "log", "message": "WALDO_GPU_THROTTLE must be a decimal between 0.01 and 1.0; throttling disabled"})
        return 1
    return value
GPU_THROTTLE = read_gpu_throttle()


# The waldo config, for settings `waldo config set` may change while the worker runs.
def config_path():
    # Join runs workers under its own config; live settings come from the one `waldo config set` changes.
    if os.environ.get("WALDO_LIVE_CONFIG"):
        return os.environ["WALDO_LIVE_CONFIG"]
    if os.environ.get("WALDO_CONFIG"):
        return os.environ["WALDO_CONFIG"]
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/waldo/config.json")
    return os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "waldo", "config.json")


live_config = {"read": -math.inf, "value": {}}


def live_setting(section, key):
    """A value from the waldo config, re-read at most every 30 seconds while the worker runs."""
    now = time.monotonic()
    if now - live_config["read"] >= 30:
        live_config["read"] = now
        try:
            with open(config_path(), encoding="utf-8") as file:
                live_config["value"] = json.load(file)
        except (OSError, ValueError):
            live_config["value"] = {}
    configured = live_config["value"].get(section) if isinstance(live_config["value"], dict) else None
    return configured.get(key) if isinstance(configured, dict) else None


# checkpoint_due saves every `every` steps, and also once `minutes` of wall clock have passed since
# the last save (training.checkpoint-minutes), so slow training still stops cheaply.
def checkpoint_due(step, every, saved_at, now, minutes):
    if every <= 0:
        return False
    return step % every == 0 or (isinstance(minutes, (int, float)) and minutes > 0 and now - saved_at >= minutes * 60)


# WALDO_GPU_THROTTLE is the ceiling; `waldo config set gpu.throttle` moves the live budget under it.
def live_gpu_throttle():
    configured = live_setting("gpu", "throttle")
    if isinstance(configured, (int, float)) and 0 <= configured <= 1:
        return min(configured, GPU_THROTTLE)
    return GPU_THROTTLE


# idle_after sleeps so GPU work since started is the live budget's share of wall-clock time; 0 pauses.
def idle_after(started):
    elapsed = time.perf_counter() - started
    throttle = live_gpu_throttle()
    if throttle == 0:
        emit("event", event={"kind": "log", "message": "paused: gpu.throttle is 0 until `waldo config set gpu.throttle` raises it"})
        while throttle == 0:
            time.sleep(30)
            throttle = live_gpu_throttle()
        emit("event", event={"kind": "log", "message": f"resumed at gpu.throttle {throttle}"})
    if throttle < 1:
        time.sleep(elapsed * (1 / throttle - 1))


# WALDO_PROGRESS_HEARTBEAT_SECONDS is how long a run may go without a progress line before the
# worker prints one anyway, so a long 1% interval does not look like a hang. Default 300; 0 turns
# the heartbeat off.
DEFAULT_PROGRESS_HEARTBEAT_SECONDS = 300


def read_progress_heartbeat():
    raw = os.environ.get("WALDO_PROGRESS_HEARTBEAT_SECONDS")
    if raw is None or not raw.strip():
        return DEFAULT_PROGRESS_HEARTBEAT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        emit("event", event={"kind": "log", "message": f"WALDO_PROGRESS_HEARTBEAT_SECONDS must be a non-negative number of seconds; using {DEFAULT_PROGRESS_HEARTBEAT_SECONDS}"})
        return DEFAULT_PROGRESS_HEARTBEAT_SECONDS
    return value
PROGRESS_HEARTBEAT_SECONDS = read_progress_heartbeat()


def progress_due(step, target_steps, last_report, now, heartbeat_seconds):
    report_every = max(1, target_steps // 100)
    if step == 1 or step == target_steps or step % report_every == 0:
        return True
    return heartbeat_seconds > 0 and now - last_report >= heartbeat_seconds


def artifact(path, logical_path):
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
            size += len(block)
    return {"path": logical_path, "sha256": digest.hexdigest(), "bytes": size}


def write_json(path, value):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def commit_directory(temporary, destination):
    for root, _, files in os.walk(temporary):
        for name in files:
            descriptor = os.open(os.path.join(root, name), os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    descriptor = os.open(temporary, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    backup = None
    if os.path.exists(destination):
        backup = destination + f".stale-{os.getpid()}"
        if os.path.exists(backup):
            shutil.rmtree(backup)
        os.replace(destination, backup)
    try:
        os.replace(temporary, destination)
    except BaseException:
        if backup is not None and not os.path.exists(destination) and os.path.exists(backup):
            os.replace(backup, destination)
        raise
    if backup is not None and os.path.exists(backup):
        shutil.rmtree(backup)
    descriptor = os.open(os.path.dirname(destination), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def sweep_checkpoint_trash(artifact_directory):
    # openwaldo/waldo#66: remove checkpoint directories left behind by an
    # interrupted prune or save so a restarted worker can finish the cleanup.
    directory = os.path.join(artifact_directory, "checkpoints")
    if not os.path.isdir(directory):
        return
    for name in os.listdir(directory):
        if not (name.startswith(".pruning-") or ".tmp-" in name):
            continue
        path = os.path.join(directory, name)
        if os.path.isdir(path) and not os.path.islink(path):
            try:
                shutil.rmtree(path)
            except OSError:
                pass


class Attention(nn.Module):
    def __init__(self, hidden, heads, kv_heads, qk_normalization=False):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = hidden // heads
        self.qk_normalization = qk_normalization
        kv_width = self.head_dim * kv_heads
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, kv_width, bias=False)
        self.v_proj = nn.Linear(hidden, kv_width, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=10000)

    def __call__(self, value):
        batch, length, _ = value.shape
        query = self.q_proj(value).reshape(batch, length, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        key = self.k_proj(value).reshape(batch, length, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        val = self.v_proj(value).reshape(batch, length, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        query = self.rope(query)
        key = self.rope(key)
        if self.qk_normalization:
            query = query * mx.rsqrt(mx.mean(query * query, axis=-1, keepdims=True) + 1e-6)
            key = key * mx.rsqrt(mx.mean(key * key, axis=-1, keepdims=True) + 1e-6)
        attended = mx.fast.scaled_dot_product_attention(
            query, key, val, scale=self.head_dim ** -0.5, mask="causal"
        )
        attended = attended.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(attended)


class FeedForward(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate = nn.Linear(hidden, intermediate, bias=False)
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)

    def __call__(self, value):
        return self.down(nn.silu(self.gate(value)) * self.up(value))


RESIDUAL_OUT_SUFFIXES = (
    "o_proj.weight",
    "out_proj.weight",
    "feed_forward.down.weight",
    "down_proj.weight",
)


def is_residual_output_path(path):
    return any(path.endswith(suffix) for suffix in RESIDUAL_OUT_SUFFIXES)


def resolve_residual_lr_scale(architecture, optimizer_parameters):
    """Return residual-output LR multiplier matching depth-scaled residual init std 1/sqrt(2L)."""
    mode = (optimizer_parameters or {}).get("residual_lr_scale", "")
    if mode == "none":
        return 1.0
    num_layers = max(int(architecture.get("layers", 1)), 1)
    if mode == "depth-matched":
        return 1.0 / math.sqrt(2.0 * num_layers)
    if architecture.get("initialization", "normal") == "depth-scaled":
        return 1.0 / math.sqrt(2.0 * num_layers)
    return 1.0


def is_legacy_mlx_flat_optimizer_state(unflattened):
    """Return True when restored MLX optimizer state comes from a single flat optim.AdamW."""
    return isinstance(unflattened, dict) and "base" not in unflattened and "residual" not in unflattened


class DepthScaledAdamW:
    """Apply depth-matched residual_lr_scale to residual-output projections in MLX."""

    def __init__(self, learning_rate, betas, eps, weight_decay, residual_lr_scale):
        self.residual_lr_scale = float(residual_lr_scale)
        self.base_optimizer = optim.AdamW(learning_rate=learning_rate, betas=betas, eps=eps, weight_decay=weight_decay)
        self.residual_optimizer = optim.AdamW(
            learning_rate=learning_rate * self.residual_lr_scale, betas=betas, eps=eps, weight_decay=weight_decay
        )
        self._learning_rate = float(learning_rate)

    @property
    def learning_rate(self):
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        self._learning_rate = float(value)
        self.base_optimizer.learning_rate = self._learning_rate
        self.residual_optimizer.learning_rate = self._learning_rate * self.residual_lr_scale

    @property
    def state(self):
        return {"base": self.base_optimizer.state, "residual": self.residual_optimizer.state}

    @state.setter
    def state(self, value):
        self.base_optimizer.state = value.get("base", {})
        self.residual_optimizer.state = value.get("residual", {})

    def update(self, model, gradients):
        flat_params = tree_flatten(model.parameters())
        flat_grads = dict(tree_flatten(gradients))
        base_params, base_grads = [], []
        res_params, res_grads = [], []
        for path, param in flat_params:
            grad = flat_grads.get(path)
            if grad is None:
                continue
            if is_residual_output_path(path):
                res_params.append((path, param))
                res_grads.append((path, grad))
            else:
                base_params.append((path, param))
                base_grads.append((path, grad))
        merged = {}
        if base_params:
            updated_base = self.base_optimizer.apply_gradients(tree_unflatten(base_grads), tree_unflatten(base_params))
            merged.update(dict(tree_flatten(updated_base)))
        if res_params:
            updated_res = self.residual_optimizer.apply_gradients(tree_unflatten(res_grads), tree_unflatten(res_params))
            merged.update(dict(tree_flatten(updated_res)))
        model.update(tree_unflatten(list(merged.items())))


class DecoderBlock(nn.Module):
    def __init__(self, hidden, intermediate, heads, kv_heads, dropout, qk_normalization):
        super().__init__()
        self.attention_norm = nn.RMSNorm(hidden, eps=1e-5)
        self.attention = Attention(hidden, heads, kv_heads, qk_normalization)
        self.ffn_norm = nn.RMSNorm(hidden, eps=1e-5)
        self.feed_forward = FeedForward(hidden, intermediate)
        self.residual_dropout = nn.Dropout(dropout)

    def __call__(self, value):
        value = value + self.residual_dropout(self.attention(self.attention_norm(value)))
        return value + self.residual_dropout(self.feed_forward(self.ffn_norm(value)))


class DecoderLM(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.architecture = architecture
        vocabulary = architecture["vocabulary_size"]
        hidden = architecture["hidden_size"]
        self.tie_embeddings = architecture["tie_embeddings"]
        self.embedding = nn.Embedding(vocabulary, hidden)
        self.layers = [
            DecoderBlock(
                hidden,
                architecture["intermediate_size"],
                architecture["attention_heads"],
                architecture["key_value_heads"],
                architecture.get("dropout", 0.0),
                architecture.get("qk_normalization", False),
            )
            for _ in range(architecture["layers"])
        ]
        self.norm = nn.RMSNorm(hidden, eps=1e-5)
        if not self.tie_embeddings:
            self.output = nn.Linear(hidden, vocabulary, bias=False)

    def initialize(self):
        normal = nn.init.normal(mean=0.0, std=0.02)
        self.embedding.weight = normal(self.embedding.weight)
        for layer in self.layers:
            for projection in (layer.attention.q_proj, layer.attention.k_proj, layer.attention.v_proj, layer.attention.o_proj, layer.feed_forward.gate, layer.feed_forward.up, layer.feed_forward.down):
                projection.weight = normal(projection.weight)
        if not self.tie_embeddings:
            self.output.weight = normal(self.output.weight)
        if self.architecture.get("initialization", "normal") == "depth-scaled":
            residual = nn.init.normal(mean=0.0, std=0.02 / math.sqrt(2 * len(self.layers)))
            for layer in self.layers:
                layer.attention.o_proj.weight = residual(layer.attention.o_proj.weight)
                layer.feed_forward.down.weight = residual(layer.feed_forward.down.weight)

    def __call__(self, tokens):
        value = self.embedding(tokens)
        for layer in self.layers:
            value = layer(value)
        value = self.norm(value)
        if self.tie_embeddings:
            return self.embedding.as_linear(value)
        return self.output(value)


class ByteTokenizer:
    pad_id = 0
    bos_id = 1
    eos_id = 2

    def encode(self, text):
        return [byte + 3 for byte in text.encode("utf-8")] + [self.eos_id]


class FramingTokenizer:
    def __init__(self, specification):
        self.name = specification["name"]
        self.revision = specification["revision"]
        self.pad_id = int(specification["pad_id"])
        self.bos_id = int(specification["bos_id"])
        self.eos_id = int(specification["eos_id"])

    def encode_record(self, record):
        if "tokens" in record:
            return [int(token) for token in record["tokens"]] + [self.eos_id]
        if self.name == "byte":
            return [byte + 3 for byte in record["text"].encode("utf-8")] + [self.eos_id]
        raise ValueError(f"record is missing pre-tokenized IDs for {self.name}")


class Trainer:
    def __init__(self, begin, artifact_directory, artifact_prefix):
        self.begin = begin
        self.architecture = begin["architecture"]
        self.parameters = begin["parameters"]
        if self.parameters.get("activation_checkpointing", False):
            raise ValueError("MLX backend does not implement activation_checkpointing")
        if self.parameters.get("compile", False):
            raise ValueError("MLX backend does not implement the PyTorch compile control")
        self.artifact_directory = artifact_directory
        self.artifact_prefix = artifact_prefix.replace(os.sep, "/").strip("/")
        sweep_checkpoint_trash(self.artifact_directory)
        self.sequence_length = self.parameters["sequence_length"]
        self.global_batch_size = self.parameters["batch_size"]
        self.gradient_accumulation_steps = self.parameters["gradient_accumulation_steps"]
        self.batch_size = self.global_batch_size // self.gradient_accumulation_steps
        self.target_steps = self.parameters["steps"]
        self.step_number = 0
        self.replay_micro_batches = 0
        self.next_prepared_ordinal = 0
        self.saved_at = time.monotonic()  # a resume counts its minutes from here, as a fresh run does
        self.consumed_tokens = 0
        self.token_buffer = []
        self.loss_buffer = []
        self.corpus_buffer = []
        self.batch = []
        self.consumed_by_corpus = {}
        self.checkpoints = []
        self.evaluations = []
        self.evaluation_sequences = []
        self.evaluation_record_count = 0
        self.evaluation_token_targets = 0
        self.final_loss = None
        self.started = time.perf_counter()
        self.rate_window = RateWindow(self.started)
        self.last_report = self.started
        self.last_step_finished = self.started
        self.data_wait_seconds = 0.0
        self.skipped_steps = 0
        self.last_report_tokens = 0
        self.accumulation_number = 0
        self.accumulated_gradients = None
        self.accumulated_loss_sum = 0.0
        self.accumulated_tokens = 0
        self.accumulated_consumption = {}
        self.accumulated_compute_seconds = 0.0

        tokenizer = begin["tokenizer"]
        architecture_tokenizer = self.architecture["tokenizer"]
        if tokenizer["name"] != architecture_tokenizer["name"] or tokenizer["revision"] != architecture_tokenizer["revision"] or tokenizer["vocabulary_size"] != self.architecture["vocabulary_size"]:
            raise ValueError("MLX worker tokenizer framing does not match the architecture")
        self.tokenizer = FramingTokenizer(tokenizer)
        mx.random.seed(self.parameters["seed"])
        self.model = DecoderLM(self.architecture)
        self.model.initialize()
        self.parameter_count = sum(value.size for _, value in tree_flatten(self.model.parameters()))
        self.model.train()
        self.initialization = begin.get("initialization")
        if self.initialization is not None:
            self.model.load_weights(self.initialization["path"])
        requested_precision = self.parameters.get("compute_precision", "auto")
        dtype_name = self.architecture["parameter_dtype"]
        if requested_precision not in ("auto", dtype_name):
            raise ValueError("MLX compute_precision must be auto or match parameter_dtype")
        dtype = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}[dtype_name]
        if dtype != mx.float32:
            self.model.apply(lambda value: value.astype(dtype))
        mx.eval(self.model.parameters())
        optimizer_parameters = self.parameters["optimizer"]
        if optimizer_parameters["name"] != "adamw":
            raise ValueError("MLX backend currently supports only the adamw optimizer")
        self.residual_lr_scale_factor = resolve_residual_lr_scale(self.architecture, optimizer_parameters)
        if self.residual_lr_scale_factor != 1.0:
            self.optimizer = DepthScaledAdamW(
                learning_rate=self.parameters["learning_rate"],
                betas=(optimizer_parameters["beta1"], optimizer_parameters["beta2"]),
                eps=optimizer_parameters["epsilon"],
                weight_decay=optimizer_parameters["weight_decay"],
                residual_lr_scale=self.residual_lr_scale_factor,
            )
        else:
            self.optimizer = optim.AdamW(
                learning_rate=self.parameters["learning_rate"],
                betas=(optimizer_parameters["beta1"], optimizer_parameters["beta2"]),
                eps=optimizer_parameters["epsilon"],
                weight_decay=optimizer_parameters["weight_decay"],
            )
        self.resume = begin.get("resume")
        if self.resume is not None:
            self.restore_checkpoint(self.resume)
        self.loss_and_grad = nn.value_and_grad(self.model, self.loss)
        reset_peak_memory = getattr(mx, "reset_peak_memory", None)
        if reset_peak_memory is not None:
            reset_peak_memory()
        self.last_step_finished = time.perf_counter()

    def logical(self, name):
        return "/".join(part for part in (self.artifact_prefix, name) if part)

    def learning_rate(self, step):
        schedule = self.parameters["schedule"]
        base = self.parameters["learning_rate"]
        warmup = schedule["warmup_steps"]
        if warmup > 0 and step <= warmup:
            return base * step / warmup
        if schedule["name"] == "warmup-stable-warmdown":
            warmdown = schedule.get("warmdown_steps", 0)
            stable_end = self.target_steps - warmdown
            if warmdown == 0 or step <= stable_end:
                return base
            progress = min(1.0, max(0.0, (step - stable_end) / warmdown))
            return base * (1.0 - progress * (1.0 - schedule["minimum_rate_ratio"]))
        decay_steps = max(1, self.target_steps - warmup)
        progress = min(1.0, max(0.0, (step - warmup) / decay_steps))
        ratio = schedule["minimum_rate_ratio"] + (1.0 - schedule["minimum_rate_ratio"]) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return base * ratio

    def loss(self, model, inputs, targets, mask):
        logits = model(inputs)
        losses = nn.losses.cross_entropy(logits, targets, reduction="none")
        return (losses * mask).sum()

    def add_record(self, record):
        if self.step_number >= self.target_steps:
            return
        encoded = self.tokenizer.encode_record(record)
        loss_mask = record.get("loss_mask", [True] * len(encoded))
        if len(loss_mask) != len(encoded):
            raise ValueError("record loss_mask does not match framed token count")
        self.token_buffer.extend(encoded)
        self.loss_buffer.extend(loss_mask)
        self.corpus_buffer.extend([record.get("corpus", "")] * len(encoded))
        window = self.sequence_length + 1
        # Keep the overlap token for the next window. Shift the buffers only once per record.
        start = 0
        while start + window <= len(self.token_buffer) and self.step_number < self.target_steps:
            end = start + window
            self.add_sequence(
                self.token_buffer[start:end], self.loss_buffer[start + 1:end], self.corpus_buffer[start + 1:end]
            )
            start += self.sequence_length
        if start:
            del self.token_buffer[:start]
            del self.loss_buffer[:start]
            del self.corpus_buffer[:start]

    def add_evaluation_record(self, record):
        self.evaluation_record_count += 1
        tokens = self.tokenizer.encode_record(record)
        loss_mask = record.get("loss_mask")
        if "loss_mask" in record and (loss_mask is None or len(loss_mask) != len(tokens)):
            raise ValueError("evaluation record loss_mask does not match framed token count")
        window = self.sequence_length + 1
        for start in range(0, len(tokens) - 1, self.sequence_length):
            piece = tokens[start:start + window]
            if loss_mask is None:
                mask = [1.0] * (len(piece) - 1)
                self.evaluation_token_targets += len(mask)
            else:
                target_mask = loss_mask[start + 1:start + window]
                mask = [1.0 if value else 0.0 for value in target_mask]
                self.evaluation_token_targets += sum(target_mask)
            padding = window - len(piece)
            padded = piece + [self.tokenizer.pad_id] * padding
            self.evaluation_sequences.append((padded, mask + [0.0] * padding))

    def add_sequence(self, tokens, target_mask, target_corpora=None):
        if not any(target_mask) or self.step_number >= self.target_steps:
            return
        window = self.sequence_length + 1
        padded = tokens + [self.tokenizer.pad_id] * (window - len(tokens))
        mask = [float(value) for value in target_mask] + [0.0] * (self.sequence_length - len(target_mask))
        corpus_counts = {}
        for corpus, supervised in zip(target_corpora or [], target_mask):
            if supervised:
                corpus_counts[corpus] = corpus_counts.get(corpus, 0) + 1
        self.batch.append((padded, mask, corpus_counts))
        if len(self.batch) >= self.batch_size:
            self.train_batch()

    def add_prepared_sequence(self, sequence):
        ordinal = int(sequence["ordinal"])
        if ordinal < self.next_prepared_ordinal:
            raise ValueError(
                f"prepared sequence ordinal {ordinal} is not strictly increasing; expected at least {self.next_prepared_ordinal}"
            )
        self.next_prepared_ordinal = ordinal + 1
        if self.replay_micro_batches > 0:
            # WALDO's prepared stream starts at the exact checkpoint boundary,
            # so Python must not consume the already-trained prefix again.
            self.replay_micro_batches = 0
            self.rate_window.restart()
        tokens = [int(token) for token in sequence["tokens"]]
        target_mask = [float(value) for value in sequence["loss_mask"]]
        window = self.sequence_length + 1
        if len(tokens) > window or len(target_mask) != len(tokens) - 1:
            raise ValueError(f"prepared sequence {ordinal} has invalid dimensions")
        padded = tokens + [self.tokenizer.pad_id] * (window - len(tokens))
        mask = target_mask + [0.0] * (self.sequence_length - len(target_mask))
        self.batch.append((padded, mask, sequence.get("consumption", {})))

    def finish_prepared_micro_batch(self):
        if len(self.batch) != self.batch_size:
            raise ValueError(f"assembled {len(self.batch)} prepared sequences; expected {self.batch_size}")
        self.train_batch()

    def train_batch(self, final=False):
        if not self.batch or self.step_number >= self.target_steps:
            self.batch = []
            return
        if self.replay_micro_batches > 0:
            self.replay_micro_batches -= 1
            self.batch = []
            self.last_step_finished = time.perf_counter()
            if self.replay_micro_batches == 0:
                # Replay only fast-forwards the data stream. Speed is measured from the next trained step.
                self.rate_window.restart()
            return
        # A new best checkpoint is reported before its evaluation. If the worker
        # stopped between those events, score the restored weights before training.
        if self.resume and self.step_number == self.resume["step"] and self.evaluation_due():
            self.record_evaluation(None)
            self.last_step_finished = time.perf_counter()
        step_started = time.perf_counter()
        self.data_wait_seconds += max(0.0, step_started - self.last_step_finished)
        if self.accumulation_number == 0:
            self.accumulated_gradients = None
            self.accumulated_loss_sum = 0.0
            self.accumulated_tokens = 0
            self.accumulated_consumption = {}
            self.accumulated_compute_seconds = 0.0
        tokens = mx.array([item[0] for item in self.batch], dtype=mx.int32)
        mask = mx.array([item[1] for item in self.batch], dtype=mx.float32)
        inputs = tokens[:, :-1]
        targets = tokens[:, 1:]
        next_step = self.step_number + 1
        report_every = max(1, self.target_steps // 100)
        should_report = next_step == 1 or next_step == self.target_steps or next_step % report_every == 0
        current_learning_rate = self.learning_rate(next_step)
        self.optimizer.learning_rate = current_learning_rate
        micro_seed = next_step if self.gradient_accumulation_steps == 1 else next_step * 1_000_003 + self.accumulation_number
        mx.random.seed(self.parameters["seed"] ^ micro_seed)
        loss, gradients = self.loss_and_grad(self.model, inputs, targets, mask)
        mx.eval(loss, gradients)
        valid_tokens = int(mask.sum().item())
        if not math.isfinite(float(loss.item())):
            raise NumericalIntegrityError(f"non-finite training loss at optimizer step {next_step}; no optimizer update was applied")
        if valid_tokens <= 0 and self.accumulated_tokens == 0:
            raise ValueError("gradient accumulation micro-batch has no supervised token targets")
        if self.accumulated_gradients is None:
            self.accumulated_gradients = gradients
        else:
            self.accumulated_gradients = tree_map(lambda left, right: left + right, self.accumulated_gradients, gradients)
        self.accumulated_loss_sum += float(loss.item())
        self.accumulated_tokens += valid_tokens
        for item in self.batch:
            for corpus, count in item[2].items():
                self.accumulated_consumption[corpus] = self.accumulated_consumption.get(corpus, 0) + count
        self.batch = []
        self.accumulation_number += 1
        self.accumulated_compute_seconds += max(time.perf_counter() - step_started, 1e-9)
        idle_after(step_started)
        if self.accumulation_number < self.gradient_accumulation_steps and not final:
            self.last_step_finished = time.perf_counter()
            return

        averaged_gradients = tree_map(lambda gradient: gradient / self.accumulated_tokens, self.accumulated_gradients)
        # Validate every optimizer update before mutating model or optimizer
        # state. Delayed sampling can let one bad gradient poison a long run.
        checked_started = time.perf_counter()
        squared_norm = mx.array(0.0)
        for _, gradient in tree_flatten(averaged_gradients):
            squared_norm = squared_norm + mx.sum(gradient.astype(mx.float32) ** 2)
        gradient_norm = mx.sqrt(squared_norm)
        mx.eval(gradient_norm)
        gradient_norm_value = float(gradient_norm.item())
        if not math.isfinite(gradient_norm_value):
            raise NumericalIntegrityError(f"non-finite gradient norm at optimizer step {next_step}; no optimizer update was applied")
        update_started = time.perf_counter()
        self.optimizer.update(self.model, averaged_gradients)
        mx.eval(self.model.parameters(), self.optimizer.state)
        self.accumulated_compute_seconds += max(time.perf_counter() - update_started, 1e-9)
        idle_after(checked_started)
        loss_value = self.accumulated_loss_sum / self.accumulated_tokens
        valid_tokens = self.accumulated_tokens
        step_seconds = max(self.accumulated_compute_seconds, 1e-9)
        self.step_number = next_step
        self.consumed_tokens += valid_tokens
        for corpus, count in self.accumulated_consumption.items():
            self.consumed_by_corpus[corpus] = self.consumed_by_corpus.get(corpus, 0) + count
        self.final_loss = loss_value
        self.accumulation_number = 0
        self.accumulated_gradients = None
        now = time.perf_counter()
        throughput, eta = self.rate_window.estimate(
            self.step_number, self.target_steps, self.consumed_tokens, now
        )
        if progress_due(self.step_number, self.target_steps, self.last_report, now, PROGRESS_HEARTBEAT_SECONDS):
            self.last_report = now
            peak_memory = int(getattr(mx, "get_peak_memory", lambda: 0)())
            step_flops = 6 * self.parameter_count * valid_tokens
            emit(
                "event",
                event={
                    "kind": "progress",
                    "message": f"step {self.step_number}/{self.target_steps}, loss {loss_value:.4f}, {throughput:.0f} tokens/s",
                    "step": self.step_number,
                    "tokens": self.consumed_tokens,
                    "loss": loss_value,
                    "learning_rate": current_learning_rate,
                    "tokens_per_second": throughput,
                    "duration_seconds": step_seconds,
                    "data_wait_seconds": self.data_wait_seconds,
                    "peak_memory_bytes": peak_memory,
                    "training_flops": 6 * self.parameter_count * self.consumed_tokens,
                    "achieved_tflops": step_flops / step_seconds / 1e12,
                    "gradient_norm": gradient_norm_value,
                    "skipped_steps": self.skipped_steps,
                    "eta_seconds": eta,
                },
            )
        if self.evaluation_due():
            self.record_evaluation(loss_value)
        due = checkpoint_due(self.step_number, self.parameters["checkpoint_every"], self.saved_at, time.monotonic(),
                             live_setting("training", "checkpoint_minutes"))
        if due and not any(checkpoint["step"] == self.step_number for checkpoint in self.checkpoints):
            self.save_checkpoint()
        self.last_step_finished = time.perf_counter()

    def save_weights(self, path, kind, step):
        weights = dict(tree_flatten(self.model.parameters()))
        mx.save_safetensors(
            path,
            weights,
            metadata={
                "format": "openwaldo",
                "kind": kind,
                "schema": "1",
                "backend": "mlx",
                "backend_revision": WORKER_REVISION,
                "architecture_sha256": self.begin["architecture_sha256"],
                "run_id": self.begin["run_id"],
                "step": str(step),
            },
        )

    def save_checkpoint(self):
        self.saved_at = time.monotonic()
        name = f"checkpoints/step-{self.step_number:08d}"
        path = os.path.join(self.artifact_directory, *name.split("/"))
        temporary = path + f".tmp-{os.getpid()}"
        if os.path.exists(temporary):
            shutil.rmtree(temporary)
        os.makedirs(temporary)
        weights_path = os.path.join(temporary, "model.safetensors")
        optimizer_path = os.path.join(temporary, "optimizer.safetensors")
        state_path = os.path.join(temporary, "state.json")
        self.save_weights(weights_path, "waldo-mlx-checkpoint", self.step_number)
        optimizer_state = dict(tree_flatten(self.optimizer.state))
        mx.save_safetensors(
            optimizer_path,
            optimizer_state,
            metadata={"format": "openwaldo", "kind": "waldo-mlx-optimizer", "schema": "1", "run_id": self.begin["run_id"], "step": str(self.step_number)},
        )
        write_json(
            state_path,
            {
                "kind": "waldo-training-checkpoint",
                "schema": 1,
                "backend": "mlx",
                "backend_revision": WORKER_REVISION,
                "model_id": self.begin["model_id"],
                "run_id": self.begin["run_id"],
                "architecture_sha256": self.begin["architecture_sha256"],
                "step": self.step_number,
                "consumed_tokens": self.consumed_tokens,
                "consumption": self.consumed_by_corpus,
                "random": {"algorithm": "mlx-step-seeded-dropout-v1", "seed": self.parameters["seed"]},
            },
        )
        commit_directory(temporary, path)
        weights_path = os.path.join(path, "model.safetensors")
        optimizer_path = os.path.join(path, "optimizer.safetensors")
        state_path = os.path.join(path, "state.json")
        item = {
            "step": self.step_number,
            "tokens": self.consumed_tokens,
            "artifacts": [
                artifact(weights_path, self.logical(name + "/model.safetensors")),
                artifact(optimizer_path, self.logical(name + "/optimizer.safetensors")),
                artifact(state_path, self.logical(name + "/state.json")),
            ],
        }
        self.checkpoints.append(item)
        emit(
            "event",
            event={
                "kind": "checkpoint",
                "message": f"checkpoint step {self.step_number} persisted",
                "step": self.step_number,
                "tokens": self.consumed_tokens,
                "checkpoint": item,
            },
        )
        self.prune_checkpoints()

    def prune_checkpoints(self):
        # training.keep_last_checkpoints bounds checkpoint retention (openwaldo/waldo#66);
        # absent or 0 keeps every checkpoint, matching runs before the knob existed.
        keep = self.parameters.get("keep_last_checkpoints", 0)
        if not isinstance(keep, int) or isinstance(keep, bool) or keep <= 0:
            return
        directory = os.path.join(self.artifact_directory, "checkpoints")
        if not os.path.isdir(directory):
            return
        entries = []
        for name in os.listdir(directory):
            if not name.startswith("step-") or not name[5:].isdigit():
                continue
            path = os.path.join(directory, name)
            if os.path.isdir(path) and not os.path.islink(path):
                entries.append((int(name[5:]), path))
        entries.sort()
        if len(entries) <= keep:
            return
        retained = {step for step, _ in entries[-keep:]}
        if len(entries) >= 2:
            # Keep the previous newest for one save cycle: a Go death between
            # the checkpoint event and this prune must not leave the durable
            # resume point on a deleted directory.
            retained.add(entries[-2][0])
        best_step = None
        best_loss = None
        existing_steps = {step for step, _ in entries}
        for evaluation in self.evaluations:
            if evaluation.get("step") not in existing_steps:
                continue
            loss_value = evaluation.get("metrics", {}).get("heldout_loss")
            if loss_value is None:
                continue
            if best_loss is None or loss_value < best_loss:
                best_loss = loss_value
                best_step = evaluation.get("step")
        if best_step is not None:
            # Final selection publishes the lowest held-out checkpoint.
            retained.add(best_step)
        resume_step = (self.resume or {}).get("step")
        if isinstance(resume_step, int) and not isinstance(resume_step, bool):
            retained.add(resume_step)
        pruned = set()
        for step, path in entries:
            if step in retained:
                continue
            freed = 0
            for root, _, files in os.walk(path):
                for name in files:
                    try:
                        freed += os.path.getsize(os.path.join(root, name))
                    except OSError:
                        pass
            trash = os.path.join(directory, f".pruning-{step}-{os.getpid()}")
            try:
                os.rename(path, trash)
            except OSError as error:
                emit("event", event={"kind": "log", "message": f"checkpoint step {step} could not be pruned: {error}"})
                continue
            pruned.add(step)
            emit(
                "event",
                event={
                    "kind": "checkpoint_pruned",
                    "message": f"checkpoint step {step} pruned, freed {freed} bytes",
                    "step": step,
                    "freed_bytes": freed,
                },
            )
            try:
                shutil.rmtree(trash)
            except OSError as error:
                emit("event", event={"kind": "log", "message": f"checkpoint step {step} pruned directory could not be removed: {error}"})
        if pruned:
            self.checkpoints = [checkpoint for checkpoint in self.checkpoints if checkpoint["step"] not in pruned]

    def restore_checkpoint(self, resume):
        if resume["step"] <= 0 or resume["step"] > self.target_steps:
            raise ValueError(f"resume step {resume['step']} must be in 1..{self.target_steps}")
        paths = {os.path.basename(path): path for path in resume["paths"]}
        required = {"model.safetensors", "optimizer.safetensors", "state.json"}
        if set(paths) != required:
            raise ValueError(f"MLX checkpoint requires {sorted(required)}, found {sorted(paths)}")
        with open(paths["state.json"], "r", encoding="utf-8") as stream:
            state = json.load(stream)
        if (
            state.get("kind") != "waldo-training-checkpoint"
            or state.get("schema") != 1
            or state.get("backend") != "mlx"
            or state.get("backend_revision") != WORKER_REVISION
            or state.get("model_id") != self.begin["model_id"]
            or state.get("run_id") != self.begin["run_id"]
            or state.get("architecture_sha256") != self.begin["architecture_sha256"]
            or state.get("step") != resume["step"]
            or state.get("consumed_tokens") != resume["tokens"]
        ):
            raise ValueError("MLX checkpoint state does not match the requested run and resume point")
        self.model.load_weights(paths["model.safetensors"])
        optimizer_state = mx.load(paths["optimizer.safetensors"])
        unflattened_optimizer = tree_unflatten(list(optimizer_state.items()))
        optimizer_parameters = self.parameters["optimizer"]
        if (
            isinstance(self.optimizer, DepthScaledAdamW)
            and optimizer_parameters.get("residual_lr_scale", "") == ""
            and is_legacy_mlx_flat_optimizer_state(unflattened_optimizer)
        ):
            # Legacy depth-scaled checkpoints used a single flat optim.AdamW.
            # Preserve the flat optimizer layout and flat LR across resumed steps and subsequent checkpoints.
            self.residual_lr_scale_factor = 1.0
            self.optimizer = optim.AdamW(
                learning_rate=self.parameters["learning_rate"],
                betas=(optimizer_parameters["beta1"], optimizer_parameters["beta2"]),
                eps=optimizer_parameters["epsilon"],
                weight_decay=optimizer_parameters["weight_decay"],
            )
        self.optimizer.state = unflattened_optimizer
        mx.eval(self.model.parameters(), self.optimizer.state)
        mx.random.seed(state["random"]["seed"])
        self.step_number = resume["step"]
        self.consumed_tokens = resume["tokens"]
        self.consumed_by_corpus = state.get("consumption", {})
        self.replay_micro_batches = resume["step"] * self.gradient_accumulation_steps
        self.checkpoints = [
            checkpoint
            for checkpoint in (resume.get("checkpoints") or [resume["checkpoint"]])
            if os.path.isdir(os.path.join(self.artifact_directory, "checkpoints", f"step-{checkpoint['step']:08d}"))
        ]
        self.evaluations = list(resume.get("evaluations") or [])

    def evaluate_model(self):
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0.0
        for offset in range(0, len(self.evaluation_sequences), self.batch_size):
            batch_started = time.perf_counter()
            batch = self.evaluation_sequences[offset : offset + self.batch_size]
            tokens = mx.array([item[0] for item in batch], dtype=mx.int32)
            mask = mx.array([item[1] for item in batch], dtype=mx.float32)
            inputs = tokens[:, :-1]
            targets = tokens[:, 1:]
            logits = self.model(inputs)
            losses = nn.losses.cross_entropy(logits, targets, reduction="none")
            loss_sum = (losses * mask).sum()
            token_count = mask.sum()
            mx.eval(loss_sum, token_count)
            idle_after(batch_started)
            total_loss += float(loss_sum.item())
            total_tokens += float(token_count.item())
        self.model.train()
        return total_loss / total_tokens

    def evaluation_due(self):
        if not self.evaluation_sequences:
            return False
        if self.evaluations and self.evaluations[-1]["step"] >= self.step_number:
            return False
        evaluate_every = self.parameters["evaluate_every"]
        safety_steps = {1}
        return self.step_number in safety_steps or (evaluate_every > 0 and self.step_number % evaluate_every == 0)

    def record_evaluation(self, _training_loss):
        if not self.evaluation_sequences:
            return
        loss_value = self.evaluate_model()
        item = {
            "step": self.step_number,
            "tokens": self.consumed_tokens,
            "metrics": {
                "heldout_loss": loss_value,
                "heldout_perplexity": math.exp(min(loss_value, 80.0)),
                "heldout_nll_sum": loss_value * self.evaluation_token_targets,
                "heldout_target_tokens": float(self.evaluation_token_targets),
                "heldout_utf8_bytes": float(self.begin["evaluation_set"]["text_bytes"]),
                "heldout_bits_per_byte": (
                    loss_value * self.evaluation_token_targets
                    / (math.log(2.0) * self.begin["evaluation_set"]["text_bytes"])
                    if self.begin["evaluation_set"]["text_bytes"] > 0
                    else 0.0
                ),
            },
        }
        self.evaluations.append(item)
        earlier = [evaluation["metrics"]["heldout_loss"] for evaluation in self.evaluations[:-1] if evaluation["step"] > 0]
        if self.step_number > 0 and (not earlier or loss_value < min(earlier)) and not any(checkpoint["step"] == self.step_number for checkpoint in self.checkpoints):
            self.save_checkpoint()
        emit(
            "event",
            event={
                "kind": "evaluation",
                "message": f"step {self.step_number} held-out loss {loss_value:.4f}",
                "step": self.step_number,
                "tokens": self.consumed_tokens,
                "evaluation": item,
            },
        )

    def verify_evaluation_stream(self):
        evaluation_set = self.begin["evaluation_set"]
        if self.evaluation_record_count != evaluation_set["records"] or self.evaluation_token_targets != evaluation_set["token_targets"]:
            raise ValueError(
                f"evaluation stream has {self.evaluation_record_count} records and {self.evaluation_token_targets} targets; "
                f"run BOM pins {evaluation_set['records']} records and {evaluation_set['token_targets']} targets"
            )

    def evaluate_only(self):
        """Scores the initialization weights on the held-out records; trains and writes nothing."""
        self.verify_evaluation_stream()
        if not self.evaluation_sequences:
            raise ValueError("evaluate-only run has no held-out records")
        self.record_evaluation(None)
        emit(
            "complete",
            observation={
                "simulated": False,
                "steps": 0,
                "consumed_tokens": 0,
                "checkpoints": [],
                "evaluations": self.evaluations,
                "selected_checkpoint": None,
                "artifacts": [],
                "consumption": [],
            },
        )

    def finish(self):
        self.verify_evaluation_stream()
        if self.step_number < self.target_steps and len(self.token_buffer) > 1:
            target_mask = self.loss_buffer[1 : self.sequence_length + 1]
            self.add_sequence(self.token_buffer[: self.sequence_length + 1], target_mask, self.corpus_buffer[1 : self.sequence_length + 1])
        if self.step_number < self.target_steps and self.batch:
            self.train_batch(final=True)
        elif self.step_number < self.target_steps and self.accumulation_number > 0:
            padding = [self.tokenizer.pad_id] * (self.sequence_length + 1)
            zero_mask = [0.0] * self.sequence_length
            self.batch = [(padding, zero_mask, {})]
            self.train_batch(final=True)
        if self.step_number != self.target_steps:
            raise ValueError(
                f"canonical stream produced only {self.step_number} training steps; profile requires {self.target_steps}"
            )
        # evaluate_every=0 disables periodic evaluation, not the terminal
        # artifact-quality gate. If a held-out set exists, every completed real
        # run must validate and select its published inference artifact.
        if self.evaluation_sequences and (not self.evaluations or self.evaluations[-1]["step"] != self.step_number):
            self.record_evaluation(self.final_loss)
        # Final selection needs a checkpoint at the last step even without periodic checkpoints.
        if (self.parameters["checkpoint_every"] > 0 or self.parameters.get("artifact_selection") == "final") and (
            not self.checkpoints or self.checkpoints[-1]["step"] != self.step_number
        ):
            self.save_checkpoint()

        weights_name = "model.safetensors"
        weights_path = os.path.join(self.artifact_directory, weights_name)
        evaluated_checkpoints = {checkpoint["step"]: checkpoint for checkpoint in self.checkpoints}
        candidates = [evaluation for evaluation in self.evaluations if evaluation["step"] in evaluated_checkpoints]
        if self.parameters.get("artifact_selection") == "final":
            # The run's last weights, still verified against their held-out loss.
            candidates = [evaluation for evaluation in candidates if evaluation["step"] == self.step_number]
        selected_evaluation = min(candidates, key=lambda evaluation: evaluation["metrics"]["heldout_loss"]) if candidates else None
        selected_checkpoint = None if selected_evaluation is None else evaluated_checkpoints[selected_evaluation["step"]]
        selected_step = self.step_number
        selection = None
        if selected_checkpoint is not None:
            selected_step = selected_checkpoint["step"]
            selected_path = os.path.join(self.artifact_directory, "checkpoints", f"step-{selected_step:08d}", "model.safetensors")
            self.model.load_weights(selected_path)
            mx.eval(self.model.parameters())
        self.save_weights(weights_path, "waldo-mlx-model", selected_step)
        if selected_evaluation is not None:
            live_loss = selected_evaluation["metrics"]["heldout_loss"]
            self.model.load_weights(weights_path)
            mx.eval(self.model.parameters())
            artifact_loss = self.evaluate_model()
            tolerance = max(0.02, abs(live_loss) * 0.01)
            if not math.isfinite(artifact_loss):
                raise ArtifactIntegrityError("saved artifact held-out loss is not finite")
            if abs(artifact_loss - live_loss) > tolerance:
                raise ArtifactIntegrityError(
                    f"saved artifact held-out loss {artifact_loss:.6f} does not match selected checkpoint "
                    f"loss {live_loss:.6f} within tolerance {tolerance:.6f}"
                )
            selected_evaluation["metrics"]["live_compiled_heldout_loss"] = live_loss
            selected_evaluation["metrics"]["artifact_heldout_loss"] = artifact_loss
            selected_evaluation["metrics"]["artifact_heldout_perplexity"] = math.exp(min(artifact_loss, 80.0))
            selected_evaluation["metrics"]["artifact_loss_delta"] = artifact_loss - live_loss
            selection = {"step": selected_evaluation["step"], "tokens": selected_evaluation["tokens"], "metric": "heldout_loss", "value": live_loss}
            emit("event", event={"kind": "log", "message": f"selected checkpoint step {selected_step} and verified the model artifact at held-out loss {artifact_loss:.4f}", "step": selected_evaluation["step"], "tokens": selected_evaluation["tokens"]})
        config_name = "config.json"
        config_path = os.path.join(self.artifact_directory, config_name)
        write_json(
            config_path,
            {
                "kind": "waldo-mlx-model-config",
                "schema": 1,
                "architecture_sha256": self.begin["architecture_sha256"],
                "architecture": self.architecture,
                "training_profile": self.parameters,
                "initialization": None if self.initialization is None else {
                    "source_type": self.initialization.get("source_type", "run"),
                    "source_id": self.initialization.get("source_id", self.initialization.get("source_run_id")),
                    "source_run_id": self.initialization.get("source_run_id"),
                    "artifact": self.initialization["artifact"],
                },
                "backend": {"name": "mlx", "revision": WORKER_REVISION, "version": importlib.metadata.version("mlx")},
            },
        )
        tokenizer_name = "tokenizer.json"
        tokenizer_path = os.path.join(self.artifact_directory, tokenizer_name)
        write_json(
            tokenizer_path,
            {
                "kind": "waldo-tokenizer",
                "schema": 1,
                **self.begin["tokenizer"],
            },
        )
        outputs = [
            artifact(weights_path, self.logical(weights_name)),
            artifact(config_path, self.logical(config_name)),
            artifact(tokenizer_path, self.logical(tokenizer_name)),
        ]
        emit(
            "complete",
            observation={
                "simulated": False,
                "steps": self.step_number,
                "consumed_tokens": self.consumed_tokens,
                "final_loss": self.final_loss,
                "checkpoints": self.checkpoints,
                "evaluations": self.evaluations,
                "selected_checkpoint": selection,
                "artifacts": outputs,
                "consumption": [
                    {"corpus": corpus, "token_targets": targets}
                    for corpus, targets in sorted(self.consumed_by_corpus.items())
                ],
            },
        )


def run():
    if len(sys.argv) != 3:
        raise ValueError("worker requires artifact directory and artifact prefix")
    artifact_directory = os.path.abspath(sys.argv[1])
    artifact_prefix = sys.argv[2]
    os.makedirs(artifact_directory, exist_ok=True)
    trainer = None
    ended = False
    for line in sys.stdin:
        frame = json.loads(line)
        if frame.get("schema") != PROTOCOL_SCHEMA:
            raise ValueError(f"unsupported worker input schema {frame.get('schema')}")
        kind = frame.get("kind")
        if kind == "begin":
            if trainer is not None:
                raise ValueError("worker received duplicate begin frame")
            trainer = Trainer(frame["begin"], artifact_directory, artifact_prefix)
        elif kind == "record":
            if trainer is None or ended:
                raise ValueError("worker received record outside stream")
            trainer.add_record(frame["record"])
        elif kind == "sequence":
            if trainer is None or ended:
                raise ValueError("worker received prepared sequence outside stream")
            trainer.add_prepared_sequence(frame["sequence"])
        elif kind == "micro_batch_end":
            if trainer is None or ended:
                raise ValueError("worker received micro-batch boundary outside stream")
            trainer.finish_prepared_micro_batch()
        elif kind == "evaluation_record":
            if trainer is None or ended:
                raise ValueError("worker received evaluation record outside stream")
            trainer.add_evaluation_record(frame["record"])
        elif kind == "end":
            if trainer is None or ended:
                raise ValueError("worker received invalid end frame")
            ended = True
        else:
            raise ValueError(f"unsupported worker input kind {kind!r}")
    if trainer is None or not ended:
        raise ValueError("worker input ended without begin/end framing")
    if trainer.begin.get("evaluate_only"):
        trainer.evaluate_only()
    else:
        trainer.finish()


Attention = WALDO_SHARED_ATTENTION
FeedForward = WALDO_SHARED_FEED_FORWARD
DecoderBlock = WALDO_SHARED_DECODER_BLOCK
DecoderLM = WALDO_SHARED_DECODER_LM
ByteTokenizer = WALDO_SHARED_BYTE_TOKENIZER

try:
    run()
except Exception as error:
    traceback.print_exc(file=sys.stderr)
    error_class = ""
    if isinstance(error, ArtifactIntegrityError):
        error_class = "artifact-integrity"
    elif isinstance(error, NumericalIntegrityError):
        error_class = "numerical-integrity"
    emit("error", error=str(error), error_class=error_class)
    sys.exit(1)
