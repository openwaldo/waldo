# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
"""Tiny CUDA autograd/NCCL trainer for opt-in distributed qualification."""
import hashlib
import json
import math
import os
import struct
import sys


def emit(kind, **fields):
    if int(os.environ.get("RANK", "0")) != 0:
        return
    print(json.dumps(dict(kind=kind, protocol=1, **fields)), flush=True)


def weights(value):
    header = json.dumps({'weight': dict(dtype='F64', shape=[1], data_offsets=[0, 8])}).encode()
    header += b' ' * (-len(header) % 8)
    return struct.pack('<Q', len(header)) + header + struct.pack('<d', value)


def save(directory, path, raw, role, fmt):
    if rank != 0:
        return dict(path=path, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), role=role, format=fmt)
    target = os.path.join(directory, path)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, 'wb') as f:
        f.write(raw)
    return dict(path=path, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), role=role, format=fmt)


import torch
import torch.distributed as dist
command = sys.argv[1]
rank = int(os.environ.get('RANK', '0'))
world = int(os.environ.get('WORLD_SIZE', '1'))
local_rank = int(os.environ.get('LOCAL_RANK', '0'))
if command != 'resolve':
    assert world == 2, 'qualification requires two ranks'
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl')
    # This fixture runs one node. Production trainers fan out node-local stdin.
    payload = sys.stdin.read().encode() if rank == 0 else b''
    length = torch.tensor([len(payload)], dtype=torch.int64, device='cuda')
    dist.broadcast(length, src=0)
    buffer = torch.tensor(list(payload), dtype=torch.uint8, device='cuda') if rank == 0 else torch.empty(length.item(), dtype=torch.uint8, device='cuda')
    dist.broadcast(buffer, src=0)
    import io
    sys.stdin = io.StringIO(bytes(buffer.tolist()).decode())
request = json.loads(sys.stdin.readline())
if command == 'resolve':
    parameters = {'rate': 0.1, **request['parameters']['external_trainer_parameters']}
    emit('resolve', parameters=dict(external_trainer_parameters=parameters),
         batch=dict(micro_batch_sequences=request['data']['batch_size']//request['world']['world_size'], accumulation_steps=1, world_size=request['world']['world_size']),
         runtime=dict(frameworks={'torch': torch.__version__}, devices=[dict(name=torch.cuda.get_device_name(i), kind='cuda', memory_bytes=torch.cuda.get_device_properties(i).total_memory) for i in range(torch.cuda.device_count())], driver='unavailable', cuda=torch.version.cuda))
    sys.exit(0)
assert command in ('train', 'evaluate')
begin = request['begin']
state = dict(step=0, tokens=0, weight=0.0, counts={})
if begin['initialization']:
    with open(begin['initialization']['path'], 'rb') as f:
        state['weight'] = struct.unpack('<d', f.read()[-8:])[0]
if begin['resume']:
    with open(next(v for k, v in begin['resume']['paths'].items() if k.endswith('state.json'))) as f:
        state = json.load(f)
evaluations = []
records = []
for line in sys.stdin:
    frame = json.loads(line)
    if frame['kind'] == 'end':
        break
    if frame['kind'] == 'evaluation_record':
        evaluations.append(frame['record'])
    elif frame['kind'] == 'record':
        records.append(frame['record'])

def evaluation(step, tokens):
    targets = sum(sum(r['loss_mask']) for r in evaluations)
    text_bytes = sum(r['text_bytes'] for r in evaluations)
    loss = 1 + step / 10
    return dict(step=step, tokens=tokens, target_tokens=targets, text_bytes=text_bytes, nll_sum=targets * loss, loss=loss, bits_per_byte=targets * loss / (text_bytes * math.log(2)))

if command == 'evaluate':
    emit('evaluate', evaluation=evaluation(0, 0))
    sys.exit(0)
batch = begin['data']['batch_size']
observed = []
candidates = {}
# Persisted histories from earlier attempts are reconstructed deterministically.
for step in range(1, state['step'] + 1):
    observed.append(evaluation(step, step * batch * begin['data']['sequence_length']))
for start in range(0, len(records), batch):
    chunk = records[start:start + batch]
    assert len(chunk) == batch
    parameter = torch.tensor(state['weight'], dtype=torch.float64, device='cuda', requires_grad=True)
    local_sum = sum(token for r in chunk if r['ordinal'] % world == rank for token, mask in zip(r['tokens'][1:], r['loss_mask']) if mask)
    loss = parameter * local_sum
    loss.backward()
    dist.all_reduce(parameter.grad)
    state['weight'] += parameter.grad.item() * begin['parameters']['external_trainer_parameters']['rate']
    for r in chunk:
        assert 'text' not in r
        for corpus, n in r['consumption'].items():
            state['tokens'] += n
            state['counts'][corpus] = state['counts'].get(corpus, 0) + n
    state['step'] += 1
    step, tokens = state['step'], state['tokens']
    files = [save(begin['paths']['checkpoints'], f'{step}/state.json', json.dumps(state).encode(), 'resume-state', 'json'),
             save(begin['paths']['checkpoints'], f'{step}/model.safetensors', weights(state['weight']), 'weights', 'safetensors')]
    candidates[step] = weights(state['weight'])
    emit('event', event=dict(kind='progress', step=step, tokens=tokens, loss=1.0))
    emit('event', event=dict(kind='checkpoint', step=step, tokens=tokens, checkpoint=dict(step=step, tokens=tokens, artifacts=files)))
    if evaluations:
        measured = evaluation(step, tokens)
        observed.append(measured)
        emit('event', event=dict(kind='evaluation', step=step, tokens=tokens, evaluation=measured))
selected = state['step'] if begin['data']['artifact_selection'] == 'final' or not evaluations else 1
if selected in candidates:
    payload = candidates[selected]
else:
    with open(os.path.join(begin['paths']['checkpoints'], str(selected), 'model.safetensors'), 'rb') as f:
        payload = f.read()
artifact = save(begin['paths']['artifacts'], 'model.safetensors', payload, 'weights', 'safetensors')
measured = next((e for e in observed if e['step'] == selected), None)
emit('complete', complete=dict(steps=state['step'], consumed_tokens=state['tokens'], artifacts=[artifact], artifact_profile='safetensors', consumption=[dict(corpus=k, token_targets=v) for k, v in state['counts'].items()], evaluations=observed,
     selected_checkpoint=dict(step=selected, tokens=measured['tokens'] if measured else state['tokens'], metric='heldout_loss' if measured else '', value=measured['loss'] if measured else 0), artifact_evaluation=measured, environment={'stdlib-fixture':'1'}))

dist.barrier()
dist.destroy_process_group()
