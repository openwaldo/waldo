# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen3 causal LM reference. WALDO supplies ordered, masked token sequences."""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import traceback

import torch
import transformers
from safetensors.torch import load_model
from transformers import Qwen3Config, Qwen3ForCausalLM
from . import wire

ROOT = Path(__file__).resolve().parent.parent
STREAM = None


def read():
    value = STREAM.read() if STREAM else wire.read()
    if value.get('protocol') != 1:
        raise ValueError('unsupported protocol')
    return value


def emit(kind, **fields):
    if int(os.environ.get('RANK', '0')) == 0:
        wire.frame(kind, **fields)


def defaults(name, supplied):
    schema = json.loads((ROOT / f'{name}.json').read_text())
    if set(supplied) - schema['properties'].keys():
        raise ValueError(f'unknown {name} property')
    return {k: r['default'] for k, r in schema['properties'].items()} | supplied


def runtime():
    cuda = torch.cuda.is_available()
    devices = [dict(name=torch.cuda.get_device_name(i), kind='cuda',
                    memory_bytes=torch.cuda.get_device_properties(i).total_memory)
               for i in range(torch.cuda.device_count())] if cuda else [
                   dict(name='CPU', kind='cpu', memory_bytes=os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES'))]
    driver = 'unavailable'
    if cuda and Path('/usr/bin/nvidia-smi').is_file():
        driver = subprocess.check_output(['/usr/bin/nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip()
    return dict(frameworks={'torch': torch.__version__, 'transformers': transformers.__version__},
                devices=devices, driver=driver, cuda=torch.version.cuda or 'unavailable')


def resolve(request):
    Qwen3Config(**defaults('architecture', request['architecture']))
    params = defaults('parameters', request['parameters']['external_trainer_parameters'])
    world, batch = request['world']['world_size'], request['data']['batch_size']
    if batch % world:
        raise ValueError('batch_size must be divisible by world_size')
    # One sequence per micro-batch bounds memory. Decomposition never enters
    # the resolved recipe: changing the world must preserve portable identity.
    emit('resolve', parameters={'external_trainer_parameters': params},
         batch=dict(micro_batch_sequences=1, accumulation_steps=batch // world, world_size=world), runtime=runtime())


def declaration(path, root, role, fmt):
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    return dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size,
                sha256=digest, role=role, format=fmt)


def encoded(record, device):
    tokens, mask = record['tokens'], record['loss_mask']
    if len(tokens) != len(mask) + 1:
        raise ValueError('invalid token/mask shape')
    ids = torch.tensor([tokens], device=device)
    labels = torch.tensor([[t if m else -100 for t, m in zip(tokens[1:], mask)]], device=device)
    return ids, labels


def nll(model, record, device, precision='float32'):
    ids, labels = encoded(record, device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == 'bf16'):
        logits = model(input_ids=ids).logits[:, :-1].float()
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.flatten(), ignore_index=-100, reduction='sum')


@torch.no_grad()
def evaluate(model, records, device, step, tokens, precision='float32'):
    model.eval()
    loss = sum(nll(model, r, device, precision).item() for r in records)
    targets = sum(sum(r['loss_mask']) for r in records)
    size = sum(r['text_bytes'] for r in records)
    model.train()
    if not targets or not size or not math.isfinite(loss):
        raise ValueError('invalid held-out metrics')
    return dict(step=step, tokens=tokens, nll_sum=loss, target_tokens=targets,
                text_bytes=size, loss=loss / targets, bits_per_byte=loss / (size * math.log(2)))


def rng_state():
    state = dict(python=random.getstate(), cpu=torch.get_rng_state())
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state()
    return state


def restore_rng(state):
    random.setstate(state['python'])
    torch.set_rng_state(state['cpu'])
    if 'cuda' in state:
        torch.cuda.set_rng_state(state['cuda'])


def save_weights(model, directory):
    model.save_pretrained(directory, safe_serialization=True)
    # Transformers can serialize an internal attention hint. It is runtime
    # policy, not public model configuration and is rejected by WALDO.
    path = directory / 'config.json'
    config = json.loads(path.read_text())
    config.pop('_attn_implementation_internal', None)
    path.write_text(json.dumps(config, indent=2) + '\n')


def validate_tokenizer(config, tokenizer):
    if config.vocab_size != tokenizer['vocabulary_size']:
        raise ValueError('architecture/tokenizer vocabulary mismatch')
    for name, field in [('pad', 'pad_id'), ('bos', 'bos_id'), ('eos', 'eos_id')]:
        if field in tokenizer and getattr(config, name + '_token_id') != tokenizer[field]:
            raise ValueError('architecture/tokenizer special-token ID mismatch')
    if tokenizer.get('name') == 'qwen3-pinned':
        from .qwen_tokenizer.assets import CONFIGURATION, VOCABULARY_SIZE, SPECIAL_TOKENS, load
        if config.vocab_size != VOCABULARY_SIZE or any(
                getattr(config, name + '_token_id') != value for name, value in SPECIAL_TOKENS.items()):
            raise ValueError('architecture/Qwen3 tokenizer mismatch')
        load(CONFIGURATION)
    elif config.vocab_size != 259:
        raise ValueError('reference byte tokenizer requires vocabulary 259')


def learning_rate(params, completed, steps):
    warmup = params['warmup_steps']
    if completed < warmup:
        factor = (completed + 1) / warmup
    elif params['lr_schedule'] == 'cosine':
        progress = (completed - warmup) / max(1, steps - warmup - 1)
        factor = 0.5 * (1 + math.cos(math.pi * progress))
    else:
        factor = 1.0
    return params['learning_rate'] * factor


def execute(begin, evaluating=False):
    params = defaults('parameters', begin['parameters']['external_trainer_parameters'])
    precision = params['precision']
    data = begin['data']
    world = begin['world']['world_size']
    distributed = world > 1 and not evaluating
    rank = int(os.environ.get('RANK', '0')) if distributed else 0
    if distributed:
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        torch.distributed.init_process_group('nccl')
        if torch.distributed.get_world_size() != world:
            raise ValueError('launcher world differs from begin')
    device = torch.device('cuda', torch.cuda.current_device()) if torch.cuda.is_available() else torch.device('cpu')
    torch.set_num_threads(1)
    random.seed(params['init_seed'])
    torch.manual_seed(params['init_seed'])
    if begin['determinism'] == 'required':
        torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    config = Qwen3Config(**defaults('architecture', begin['architecture']))
    config._attn_implementation = params['attn_implementation']
    if config.vocab_size != begin['tokenizer']['vocabulary_size']:
        raise ValueError('architecture/tokenizer vocabulary mismatch')
    validate_tokenizer(config, begin['tokenizer'])
    if precision == 'bf16' and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('bf16 requires a supported CUDA device')
    if params['warmup_steps'] > data['steps']:
        raise ValueError('warmup_steps exceeds training steps')
    model = Qwen3ForCausalLM(config).to(device)
    if begin.get('initialization'):
        load_model(model, begin['initialization']['path'], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params['learning_rate'],
        betas=(params['adam_beta1'], params['adam_beta2']), eps=params['adam_epsilon'], weight_decay=params['weight_decay'])
    paths = {k: Path(v) for k, v in begin['paths'].items()}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix='attempt-', dir=paths['checkpoints']))
    history = dict(step=0, consumption={}, evaluations=[], selected=None)
    best = paths['scratch'] / 'best'
    resume = begin.get('resume')
    if resume:
        files = {Path(k).name: Path(v) for k, v in resume['paths'].items()}
        history = json.loads(files['history.json'].read_text())
        if history['consumption'] != resume['checkpoint_manifest']['consumption']:
            raise ValueError('resume consumption mismatch')
        load_model(model, files['model.safetensors'], strict=True)
        state = torch.load(files['state.pt'], map_location='cpu', weights_only=True)
        optimizer.load_state_dict(state['optimizer'])
        restore_rng(state['rng'][rank])
        if rank == 0 and history['selected']:
            best.mkdir(exist_ok=True)
            shutil.copyfile(files['best.safetensors'], best / 'model.safetensors')
    wrapped = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index]) if distributed else model
    records = []
    value = read()
    while value['kind'] == 'evaluation_record':
        records.append(value['record'])
        value = read()
    if evaluating:
        if value['kind'] != 'end':
            raise ValueError('unexpected evaluation record')
        emit('evaluate', evaluation=evaluate(model, records, device, 0, 0, precision))
        return
    ordinal = history['step'] * data['batch_size']
    while history['step'] < data['steps']:
        batch, counts = [], {}
        for _ in range(data['batch_size'] // world if distributed else data['batch_size']):
            if distributed:
                local = []
                while value['kind'] == 'record':
                    r = value['record']
                    if r['ordinal'] % world == rank:
                        local.append(r)
                    value = read()
                if value['kind'] != 'micro_batch_end' or value['ordinal'] != ordinal + world or len(local) != 1:
                    raise ValueError('invalid micro-batch boundary')
                r = local[0]
                if r['ordinal'] != ordinal + rank:
                    raise ValueError('invalid rank ordinal')
                ordinal += world
            else:
                if value['kind'] != 'record' or value['record']['ordinal'] != ordinal:
                    raise ValueError('invalid sequence ordinal')
                r = value['record']
                ordinal += 1
            batch.append(r)
            for corpus, count in r.get('consumption', {}).items():
                counts[corpus] = counts.get(corpus, 0) + count
            value = read()
        denominator = torch.tensor(sum(sum(r['loss_mask']) for r in batch), device=device)
        if distributed:
            torch.distributed.all_reduce(denominator)
            gathered = [None] * world
            torch.distributed.all_gather_object(gathered, counts)
            counts = {}
            for item in gathered:
                for corpus, count in item.items():
                    counts[corpus] = counts.get(corpus, 0) + count
        if denominator.item() <= 0:
            raise ValueError('empty supervised step')
        for group in optimizer.param_groups:
            group['lr'] = learning_rate(params, history['step'], data['steps'])
        optimizer.zero_grad(set_to_none=True)
        observed = torch.zeros((), device=device)
        for i, record in enumerate(batch):
            context = wrapped.no_sync() if distributed and i + 1 < len(batch) else contextlib.nullcontext()
            with context:
                loss = nll(wrapped, record, device, precision) / denominator
                observed += loss.detach()
                (loss * world).backward()
        if distributed:
            torch.distributed.all_reduce(observed)
        torch.nn.utils.clip_grad_norm_(model.parameters(), params['max_grad_norm'], error_if_nonfinite=True)
        optimizer.step()
        for corpus, count in counts.items():
            history['consumption'][corpus] = history['consumption'].get(corpus, 0) + count
        history['step'] += 1
        step, tokens = history['step'], sum(history['consumption'].values())
        emit('event', event=dict(kind='progress', step=step, tokens=tokens, loss=observed.item()))
        due = step == 1 or step == data['steps'] or (data['evaluate_every'] > 0 and step % data['evaluate_every'] == 0)
        metric = evaluate(model, records, device, step, tokens, precision) if records and due else None
        if metric:
            history['evaluations'].append(metric)
            if history['selected'] is None or metric['loss'] < history['selected']['value'] or data['artifact_selection'] == 'final':
                history['selected'] = dict(step=step, tokens=tokens, metric='heldout_loss', value=metric['loss'])
                if rank == 0:
                    save_weights(model, best)
        if metric or step == data['steps'] or (data['checkpoint_every'] > 0 and step % data['checkpoint_every'] == 0):
            states = [rng_state()]
            if distributed:
                local_state = states[0]
                states = [None] * world
                torch.distributed.all_gather_object(states, local_state)
            if rank == 0:
                checkpoint = attempt / str(step)
                save_weights(model, checkpoint)
                torch.save(dict(optimizer=optimizer.state_dict(), rng=states), checkpoint / 'state.pt')
                (checkpoint / 'history.json').write_text(json.dumps(history))
                if history['selected']:
                    shutil.copyfile(best / 'model.safetensors', checkpoint / 'best.safetensors')
                files = [declaration(p, paths['checkpoints'], 'weights' if p.suffix == '.safetensors' else 'resume-state',
                         'safetensors' if p.suffix == '.safetensors' else 'pickle' if p.suffix == '.pt' else 'json')
                         for p in sorted(checkpoint.iterdir())]
                emit('event', event=dict(kind='checkpoint', step=step, tokens=tokens,
                     checkpoint=dict(step=step, tokens=tokens, artifacts=files)))
                if metric:
                    emit('event', event=dict(kind='evaluation', step=step, tokens=tokens, evaluation=metric))
    if value['kind'] != 'end':
        raise ValueError('extra records after budget')
    if rank == 0:
        tokens = sum(history['consumption'].values())
        selected = history['selected'] or dict(step=data['steps'], tokens=tokens, metric='terminal', value=0.0)
        if history['selected']:
            load_model(model, best / 'model.safetensors', strict=True)
        save_weights(model, paths['artifacts'])
        if begin['tokenizer'].get('name') == 'qwen3-pinned':
            from .qwen_tokenizer.assets import save_assets
            save_assets(paths['artifacts'])
        else:
            from .tokenizer_cli import save_assets
            save_assets(paths['artifacts'], config.max_position_embeddings)
        published = Qwen3ForCausalLM.from_pretrained(paths['artifacts'], local_files_only=True,
            trust_remote_code=False, attn_implementation=params['attn_implementation']).to(device)
        result = dict(steps=data['steps'], consumed_tokens=tokens, artifact_profile='huggingface',
            artifacts=[declaration(p, paths['artifacts'], 'weights' if p.suffix == '.safetensors' else 'tokenizer' if p.name.startswith('tokenizer') else 'configuration',
                       'safetensors' if p.suffix == '.safetensors' else 'json') for p in sorted(paths['artifacts'].iterdir())],
            consumption=[dict(corpus=k, token_targets=v) for k, v in sorted(history['consumption'].items())],
            evaluations=history['evaluations'], selected_checkpoint=selected,
            environment={'torch': torch.__version__, 'transformers': transformers.__version__, 'device': str(device)})
        if records:
            result['artifact_evaluation'] = evaluate(published, records, device, selected['step'], selected['tokens'], precision)
        emit('complete', complete=result)
    if distributed:
        torch.distributed.barrier()


def main():
    global STREAM
    command = sys.argv[1]
    if command == 'train' and int(os.environ.get('WORLD_SIZE', '1')) > 1:
        from .distributed import LocalStream
        STREAM = LocalStream()
    request = read()
    if command == 'resolve' and request['kind'] == 'resolve':
        resolve(request)
    elif command in ('train', 'evaluate') and request['kind'] == 'begin':
        execute(request['begin'], command == 'evaluate')
    else:
        raise ValueError('unexpected command')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        emit('error', error=str(error), error_class='configuration')
        sys.exit(1)
    finally:
        if STREAM:
            STREAM.close()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
