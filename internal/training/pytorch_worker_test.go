// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/pytorchruntime"
)

func TestPyTorchWorkerEvaluatesEveryExecutionBoundary(t *testing.T) {
	source := string(pyTorchWorker)
	if !strings.Contains(source, `WORKER_REVISION = "`+PyTorchRevision+`"`) || !strings.Contains(source, `TORCHTITAN_REVISION = "`+TorchTitanRevision+`"`) {
		t.Fatalf("embedded PyTorch worker revisions do not match the Go adapters")
	}
	for _, expected := range []string{
		`eager_compute_loss = self.evaluate_model(self.model, mixed_precision=True, compiled=False)`,
		`self.evaluate_model(self.model, mixed_precision=True, compiled=True)`,
		`if self.parameters.get("compile", False)`,
		`eager_float32_loss = self.evaluate_model(self.model, mixed_precision=False, compiled=False)`,
		`self.evaluate_model(artifact_model, mixed_precision=False, compiled=False)`,
		`"live_eager_compute_heldout_loss": eager_compute_loss`,
		`"live_eager_heldout_loss": eager_float32_loss`,
		`"compute_precision_loss_delta": eager_compute_loss - eager_float32_loss`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("PyTorch worker omits execution-boundary evaluation %q", expected)
		}
	}
}

func TestPyTorchTrainingUsesSharedInferenceModel(t *testing.T) {
	source := pytorchruntime.WithModel(pyTorchWorker)
	for _, expected := range []string{
		`WALDO_SHARED_DECODER_LM = DecoderLM`,
		`DecoderLM = WALDO_SHARED_DECODER_LM`,
		`architecture.get("qk_normalization", False)`,
		`if self.qk_normalization:`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("composed PyTorch worker omits shared model contract %q", expected)
		}
	}
}

func TestPyTorchWorkerFailsClosedOnArtifactDegradation(t *testing.T) {
	source := string(pyTorchWorker)
	for _, expected := range []string{
		`"live_compiled_heldout_loss": compiled_loss`,
		`"live_eager_heldout_loss": eager_float32_loss`,
		`"publishable_checkpoint_heldout_loss": artifact_loss`,
		`if abs(compiled_loss - eager_compute_loss) > compile_tolerance:`,
		`disable compile or correct compiled execution before spending more compute`,
		`if abs(artifact_loss - eager_float32_loss) > tolerance:`,
		`"correct checkpoint serialization or target-dtype conversion before spending more compute"`,
		`if abs(artifact_loss - candidate_loss) > tolerance:`,
		`error_class = "artifact-integrity"`,
		`error_class = "numerical-integrity"`,
		`"value": candidate_loss`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("PyTorch worker omits fail-closed artifact behavior %q", expected)
		}
	}
}

func TestPyTorchWorkerDoesNotGateOnBFloat16PrecisionDelta(t *testing.T) {
	source := string(pyTorchWorker)
	// The bf16-vs-fp32 loss delta grows monotonically with model sharpness
	// (Jensen gap on the bf16 cross-entropy read): a fixed-percentage gate on
	// it fails healthy long runs — measured 0.036→0.219 across the 350m/20tpp
	// rung while compiled matched fp32 to 1e-4, killing a 98.4%-complete run
	// at its 378000th step. The delta must stay observability-only.
	if strings.Contains(source, `precision_tolerance`) {
		t.Fatalf("PyTorch worker still gates on the bf16-vs-fp32 precision delta")
	}
	for _, expected := range []string{
		`deliberately NOT a gate`,
		`compute_precision_loss_delta`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("PyTorch worker omits bf16-delta observability contract %q", expected)
		}
	}
}

func TestPyTorchWorkerFailsEarlyOnNumericalAndExecutionDrift(t *testing.T) {
	source := string(pyTorchWorker)
	for _, expected := range []string{
		`non-finite training loss at optimizer step`,
		`non-finite gradient norm at optimizer step`,
		`if self.parameters.get("compile", False):`,
		`safety_steps.update((min(100, self.target_steps), min(1000, self.target_steps)))`,
		`self.step_number in safety_steps`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("PyTorch worker omits early training guard %q", expected)
		}
	}
}

func TestPyTorchWorkerPublishesBestEvaluatedCheckpoint(t *testing.T) {
	source := string(pyTorchWorker)
	for _, expected := range []string{
		`candidates = [evaluation for evaluation in candidates if evaluation["step"] == self.step_number]`,
		`selected_evaluation = min(candidates, key=lambda evaluation: evaluation["metrics"]["heldout_loss"])`,
		`load_safetensors(selected_path)`,
		`"selected_checkpoint": selection`,
		`selected checkpoint step {selected_evaluation['step']}`,
		`and not any(checkpoint["step"] == self.step_number for checkpoint in self.checkpoints):`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("PyTorch worker omits best-checkpoint publication behavior %q", expected)
		}
	}
}

func TestPyTorchWorkerPrunesCheckpointRetentionSafely(t *testing.T) {
	source := string(pyTorchWorker)
	for _, expected := range []string{
		`def sweep_checkpoint_trash(artifact_directory):`,
		`sweep_checkpoint_trash(self.artifact_directory)`,
		`keep = self.parameters.get("keep_last_checkpoints", 0)`,
		`retained.add(entries[-2][0])`,
		`loss_value = evaluation.get("metrics", {}).get("heldout_loss")`,
		`retained.add(best_step)`,
		`resume_step = (self.resume or {}).get("step")`,
		`trash = os.path.join(directory, f".pruning-{step}-{os.getpid()}")`,
		`os.rename(path, trash)`,
		`shutil.rmtree(trash)`,
		`name.startswith(".pruning-") or ".tmp-" in name`,
		`except Exception as error:`,
		`checkpoint pruning failed: {error}`,
		`checkpoints = values[0]`,
		`if os.path.isdir(os.path.join(self.artifact_directory, "checkpoints", f"step-{checkpoint['step']:08d}"))`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("PyTorch worker omits safe checkpoint retention behavior %q", expected)
		}
	}
}

func TestPyTorchWorkerSeparatesResumeAndPortableWeightPrecision(t *testing.T) {
	source := string(pyTorchWorker)
	for _, expected := range []string{
		`"model_id": self.begin["model_id"]`,
		`state.get("model_id") != self.begin["model_id"]`,
		`portable=False`,
		`self.parameter_dtype if portable else None`,
		`"storage_dtype": "float32" if storage_dtype is None else self.architecture["parameter_dtype"]`,
		`self.evaluate_weight_file(checkpoint_path, quantize=True)`,
		`self.evaluate_weight_file(weights_path, quantize=False)`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("PyTorch worker omits precision boundary %q", expected)
		}
	}
}

func TestTorchTitanWorkerPartitionsGlobalBatchAcrossRanks(t *testing.T) {
	source := string(pyTorchWorker)
	for _, expected := range []string{
		`self.global_micro_batch_size = self.global_batch_size // self.gradient_accumulation_steps`,
		`self.batch_size = self.global_micro_batch_size // self.world_size`,
		`owner = self.sequence_number % self.world_size`,
		`if owner == self.rank:`,
		`if self.sequence_number % self.global_micro_batch_size == 0:`,
		`torch.distributed.all_reduce(global_metrics`,
		`torch.distributed.all_gather_object(states, local)`,
		`distinct sequences per micro-batch`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("TorchTitan worker omits distributed batch behavior %q", expected)
		}
	}
}

func TestTorchTitanWorkerKeepsSingleNodeBatchSemantics(t *testing.T) {
	source := string(pyTorchWorker)
	if !strings.Contains(source, `else:
            self.batch_size = self.global_micro_batch_size`) {
		t.Fatal("PyTorch worker no longer uses the global micro-batch on a single process")
	}
}

func TestPyTorchWorkerAccumulatesTokenNormalizedGradients(t *testing.T) {
	source := string(pyTorchWorker)
	for _, expected := range []string{
		`self.optimizer.zero_grad(set_to_none=True)`,
		`self.model.no_sync() if not synchronize_gradients else contextlib.nullcontext()`,
		`static_graph=self.gradient_accumulation_steps == 1`,
		`self.ddp_bucket_cap_mb = 128 if int(self.parallelism.get("nodes", 1)) > 1 else 25`,
		`bucket_cap_mb=self.ddp_bucket_cap_mb`,
		`DDP gradient synchronization uses {self.ddp_bucket_cap_mb} MiB buckets`,
		`if not final_accumulation:`,
		`torch._foreach_div_(gradients, denominator)`,
		`torch.nn.utils.clip_grad_norm_(parameters, math.inf, foreach=True)`,
		`foreach=not self.distributed or self.parallelism_strategy == "data-parallel"`,
		`self.optimizer.step()`,
		`self.replay_micro_batches = self.resume["step"] * self.gradient_accumulation_steps`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("PyTorch worker omits gradient accumulation behavior %q", expected)
		}
	}
}

func TestTorchTitanWorkerReportsActualTransportAndResetsExactResumeRate(t *testing.T) {
	source := string(pyTorchWorker)
	for _, expected := range []string{
		`def report_nccl_network_transport(local_rank):`,
		`torch.distributed.barrier(device_ids=[local_rank])`,
		`"GDR 1" in text or "/GDRDMA" in text`,
		`RDMA is staging GPU traffic through host memory (GDR 0)`,
		`report_nccl_network_transport(local_rank)`,
		`self.replay_micro_batches = 0
            self.rate_window.restart()`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("TorchTitan worker omits transport/resume behavior %q", expected)
		}
	}
}

func TestTorchTitanWorkerConsolidatesAccumulationMetrics(t *testing.T) {
	source := string(pyTorchWorker)
	for _, expected := range []string{
		`self.accumulated_local_loss_sum.add_(detached_loss_sum)`,
		`self.accumulated_local_valid_tokens.add_(detached_valid_tokens)`,
		`global_metrics = torch.stack((self.accumulated_local_loss_sum, self.accumulated_local_valid_tokens))`,
		`torch.distributed.all_reduce(global_metrics, op=torch.distributed.ReduceOp.SUM)`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("TorchTitan worker omits optimizer-boundary metric reduction %q", expected)
		}
	}
	if strings.Contains(source, "all_reduce(global_valid_tokens") || strings.Contains(source, "all_reduce(global_loss_sum") {
		t.Fatal("TorchTitan worker still reduces scalar metrics per microbatch")
	}
}

func TestTorchTitanWorkerSynchronizesCheckpointReplayAcrossNodes(t *testing.T) {
	source := string(pyTorchWorker)
	for _, expected := range []string{
		`restored checkpoint step {self.resume['step']}; waiting for all ranks`,
		`rank 0 restored checkpoint step {self.resume['step']}; waiting for {self.world_size - 1} other ranks`,
		`positioning each node's deterministic input stream at the checkpoint boundary`,
		`else "replaying the deterministic input stream"`,
		`torch.distributed.distributed_c10d._get_default_store()`,
		`store.wait(keys, datetime.timedelta(hours=6))`,
		`torch.distributed.barrier()`,
		`rendezvous_barrier(self.begin["run_id"], "checkpoint-replayed", self.rank, self.world_size)`,
		`checkpoint replay {replayed_steps}/{target_steps} optimizer steps complete and synchronized across all ranks`,
		`checkpoint replay {replayed_steps}/{target_steps} optimizer steps complete on rank 0`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("TorchTitan worker omits synchronized checkpoint replay behavior %q", expected)
		}
	}
	if strings.Contains(source, "replay_sync_micro_batches") {
		t.Fatal("TorchTitan worker still inserts periodic training-network barriers during checkpoint replay")
	}
}

func TestTorchTitanWorkerCompletesPartialFinalGlobalBatch(t *testing.T) {
	source := string(pyTorchWorker)
	for _, expected := range []string{
		`if max(pending) > 0:`,
		`missing = self.batch_size - len(self.batch)`,
		`zero_mask = [0.0] * self.sequence_length`,
		`self.batch.extend((padding, zero_mask, {}) for _ in range(missing))`,
		`empty slots contribute zero loss`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("TorchTitan worker omits final partial-batch behavior %q", expected)
		}
	}
	if strings.Contains(source, `if min(pending) > 0:`) {
		t.Fatal("TorchTitan worker still discards a final batch when one rank has no real sequence")
	}
}

func TestTorchTitanWorkerUsesNodeLocalIPCForData(t *testing.T) {
	source := string(pyTorchWorker)
	for _, expected := range []string{
		`WALDO_TORCH_DATA_PLANE`,
		`source_rank = node_rank * local_world`,
		`socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)`,
		`connection.sendall(header)`,
		`receive_exact(connection, byte_count)`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("TorchTitan worker omits node-local stream behavior %q", expected)
		}
	}
}

func TestPyTorchWorkerPinsMemoryAndPrecisionControls(t *testing.T) {
	source := string(pyTorchWorker)
	for _, expected := range []string{
		`checkpoint(layer, value, use_reentrant=False)`,
		`torch.compile(self.model, dynamic=False)`,
		`self.compute_dtype == torch.float16`,
		`self.scaler.scale(loss).backward()`,
		`self.scaler.unscale_(self.optimizer)`,
		`self.scaler.step(self.optimizer)`,
		`tokens.pin_memory().to(self.device, non_blocking=True)`,
		`mask.pin_memory().to(self.device, non_blocking=True)`,
		`class MuonAdamW(torch.optim.Optimizer)`,
		`zeropower_via_newton_schulz5`,
		`schedule["name"] == "warmup-stable-warmdown"`,
		`WALDO_SHARED_DECODER_LM`,
		`"scaler": self.scaler.state_dict()`,
		`self.scaler.load_state_dict(runtime.get("scaler", {}))`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("PyTorch worker omits execution control %q", expected)
		}
	}
}
