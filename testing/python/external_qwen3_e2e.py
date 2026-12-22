# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in real-CLI reference qualification. Retains all evidence in --output."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import signal
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qwen-assets', action='store_true', help='use explicitly cached Qwen3 assets and BF16/cosine')
    parser.add_argument('--prepared', action='store_true', help='retry training in a prepared workspace after preflight failure')
    parser.add_argument('--finish', action='store_true', help='finish exports/evaluation after a retained training run')
    parser.add_argument('--binary', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--environment', required=True)
    parser.add_argument('--processes', type=int, default=1)
    args = parser.parse_args()
    if not re.fullmatch(r'[0-9a-f]{40}', args.commit) or args.processes < 1:
        parser.error('a full lowercase source commit and positive process count are required')
    work = Path(args.output).resolve()
    work.mkdir(parents=True, exist_ok=args.finish or args.prepared)
    binary = str(Path(args.binary).resolve())
    env = os.environ | {'WALDO_CONFIG': str(work / 'config.json')}
    commands = json.loads((work / 'commands.json').read_text()) if args.finish or args.prepared else []

    def run(*command):
        commands.append([binary, *command])
        with (work / 'commands.json').open('w') as f:
            json.dump(commands, f, indent=2)
        with (work / f'command-{len(commands):02}.log').open('w') as log:
            subprocess.run([binary, *command], env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)

    if not args.finish:
        if not args.prepared:
            run('index', 'init', str(work / 'index'))
            for key, value in {'index': str(work / 'index'), 'lookaside': 'file://' + str(work / 'lookaside'),
                               'lookaside.cache': str(work / 'cache'), 'lookaside.scratch': str(work / 'scratch'),
                               'ingest.staging': str(work / 'staging'), 'model.root': str(work / 'models')}.items():
                run('config', 'set', key, value)
            raw = work / 'input/raw'
            raw.mkdir(parents=True)
            content = ''.join(json.dumps({'text': f'Story number {i}: A small fox found a book and read a story to its friends. They went home happy.'}) + '\n' for i in range(40)).encode()
            (raw / 'records.jsonl').write_bytes(content)
            digest = hashlib.sha256(content).hexdigest()
            tree = hashlib.sha256(f'{digest}\t{len(content)}\trecords.jsonl\n'.encode()).hexdigest()
            manifest = dict(kind='waldo-source-directory', schema=1, retrieved_at='2026-12-15T00:00:00Z',
                corpus=dict(id='qwen-e2e', title='Qwen-E2E', description='Disposable reference qualification fixture.'),
                sources=[dict(id='qwen-e2e', path='', license='CC0-1.0',
                    source=dict(name='qwen-e2e', version='1', url='https://example.invalid/qwen-e2e', category='public-dataset',
                                license_evidence={'declaration': 'CC0-1.0'}),
                    input=dict(format='jsonl', type='record-map', fields={'text': ['text']}), artifacts=[])],
                fetcher={'name': 'qwen-e2e'}, raw=dict(path='raw', file_count=1, byte_count=len(content), tree_sha256=tree))
            (work / 'input/manifest.json').write_text(json.dumps(manifest))
            run('index', 'ingest', str(work / 'input'), str(work / 'index/core/qwen-e2e'))
            overlays = list((work / 'staging').glob('*/contribution'))
            assert len(overlays) == 1, overlays
            shutil.copytree(overlays[0], work / 'index', dirs_exist_ok=True)
            run('index', 'audit', str(work / 'index/core/qwen-e2e'))
            source = dict(repository='https://github.com/kyleishie/waldo.git', commit=args.commit, path='examples/trainers/qwen3-hf')
            compose = dict(kind='waldo-model-compose', schema=1, trainer=dict(source=source, environment=args.environment),
                tokenizer=dict(source=source, configuration={}), architecture={'vocab_size': 259, 'attention_dropout': 0.1},
                stages=[dict(name='train', type='pre-training', objective='causal-language-modeling', corpora=['core/qwen-e2e'],
                    parameters=dict(steps=12, batch_size=4, sequence_length=16, seed=42, checkpoint_every=1, evaluate_every=2,
                        evaluation_fraction=0.2, evaluation_max_records=8, evaluation_max_bytes=8192,
                        artifact_selection='final', external_trainer_parameters={'learning_rate': 0.001}))])
            if args.qwen_assets:
                lock = json.loads((Path(__file__).resolve().parents[2] / 'examples/trainers/qwen3-hf/qwen3_hf/qwen_tokenizer/assets.lock.json').read_text())
                compose['tokenizer'] = dict(source=source | {'path': source['path'] + '/qwen3_hf/qwen_tokenizer'},
                    configuration={name: entry['sha256'] for name, entry in lock['files'].items()})
                compose['architecture'].update(vocab_size=151936, pad_token_id=151643, bos_token_id=151643, eos_token_id=151645)
                compose['stages'][0]['parameters']['external_trainer_parameters'].update(precision='bf16', lr_schedule='cosine', warmup_steps=2)
            compose_path = work / 'compose.json'
            compose_path.write_text(json.dumps(compose, indent=2))
            launch = ['--launch-profile', 'distributed', '--processes-per-node', str(args.processes)] if args.processes > 1 else []
        else:
            assert not (work / 'models/resumed').exists(), 'prepared retry requires no interrupted model'
            compose_path = work / 'compose.json'
            compose = json.loads(compose_path.read_text())
            assert compose['trainer']['source']['commit'] == args.commit
            launch = ['--launch-profile', 'distributed', '--processes-per-node', str(args.processes)] if args.processes > 1 else []
        run('model', 'train', 'control', str(compose_path), *launch)
        # Wait for WALDO's committed RUN.json checkpoint, then interrupt the CLI.
        command = [binary, 'model', 'train', 'resumed', str(compose_path), *launch]
        commands.append(command)
        (work / 'commands.json').write_text(json.dumps(commands, indent=2))
        interrupted = False
        with (work / 'interrupt.log').open('w') as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                deadline = time.monotonic() + 1800
                while process.poll() is None and time.monotonic() < deadline:
                    for path in (work / 'models/resumed').rglob('RUN.json'):
                        record = json.loads(path.read_text())
                        if record.get('external', {}).get('checkpoints'):
                            process.send_signal(signal.SIGINT)
                            interrupted = True
                            break
                    if interrupted:
                        break
                    time.sleep(0.01)
                process.wait(timeout=60)
                assert interrupted and process.returncode != 0, 'run completed without a committed-checkpoint interruption'
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=60)
        before = [(p, p.read_bytes()) for p in (work / 'models/resumed').rglob('RUN-BOM.json')]
        run('model', 'train', 'resumed', str(compose_path), *launch)
        assert before and all(p.read_bytes() == contents for p, contents in before), 'resume changed immutable run BOM'
    else:
        compose_path = work / 'compose.json'
        compose = json.loads(compose_path.read_text())
        launch = ['--launch-profile', 'distributed', '--processes-per-node', str(args.processes)] if args.processes > 1 else []
    provider = dict(kind='waldo-disclosure-provider', schema=1,
        provider=dict(name='OpenWALDO E2E', address='1 Test Way, Test City', contact='test@example.invalid'),
        code_of_practice_status='not-assessed', copyright_policy_url='https://example.invalid/copyright')
    (work / 'provider.json').write_text(json.dumps(provider))
    run('config', 'set', 'disclosure.provider', str(work / 'provider.json'))
    for name in ('control', 'resumed'):
        run('model', 'summary', name, '--json')
        run('model', 'bom', name, str(work / f'{name}-bom.json'), '--force')
        run('model', 'export', name, str(work / f'{name}-hf'), '--format', 'huggingface', '--allow-incomplete')
    assert (work / 'control-hf/model.safetensors').read_bytes() == (work / 'resumed-hf/model.safetensors').read_bytes(), 'resume weight mismatch'
    run_boms = {str(p): p.read_bytes() for p in (work / 'models/resumed').rglob('RUN-BOM.json')}
    run('model', 'train', 'resumed', str(compose_path), '--evaluate-only')
    assert run_boms == {str(p): p.read_bytes() for p in (work / 'models/resumed').rglob('RUN-BOM.json')}, 'evaluation created or changed runs'
    run('model', 'export', 'resumed', str(work / 'resumed-waldo'), '--format', 'waldo', '--allow-incomplete')
    compose['base'] = {'model': 'resumed'}
    compose['stages'][0]['parameters']['steps'] = 2
    fine = work / 'finetune.json'
    fine.write_text(json.dumps(compose, indent=2))
    run('model', 'train', 'finetuned', str(fine), *launch)
    run('model', 'bom', 'finetuned', str(work / 'finetuned-bom.json'))
    for name in ('control', 'resumed', 'finetuned'):
        record = json.loads((work / f'models/{name}/MODEL.json').read_text())
        assert record['kind'] == 'waldo-external-model' and record['schema'] == 1
        if name == 'finetuned':
            assert record.get('parent'), 'missing native parent pin'
    # Import Transformers from WALDO's own verified environment in a fresh process.
    environments = list((Path(env.get('WALDO_APPLICATION_CACHE', work / 'models/.applications')) / 'environments').rglob('bin/python'))
    assert environments, 'application interpreter missing'
    code = 'from transformers import AutoModelForCausalLM, AutoTokenizer; import sys; m=AutoModelForCausalLM.from_pretrained(sys.argv[1], trust_remote_code=False, local_files_only=True); t=AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=False, local_files_only=True); print(type(m).__name__, type(t).__name__)'
    with (work / 'transformers-load.log').open('w') as log:
        subprocess.run([str(environments[0]), '-E', '-s', '-c', code, str(work / 'resumed-hf')], check=True, stdout=log, stderr=subprocess.STDOUT, timeout=120)
    if args.qwen_assets:
        lock = json.loads((Path(__file__).resolve().parents[2] / 'examples/trainers/qwen3-hf/qwen3_hf/qwen_tokenizer/assets.lock.json').read_text())
        for name, entry in lock['files'].items():
            data = (work / 'resumed-hf' / name).read_bytes()
            assert len(data) == entry['bytes'] and hashlib.sha256(data).hexdigest() == entry['sha256']
    attempts = [json.loads(p.read_text())['attempts'] for p in (work / 'models/resumed').rglob('RUN.json')]
    assert len(attempts) == 1 and len(attempts[0]) == 2
    assert [a['state'] for a in attempts[0]] == ['interrupted', 'complete']
    for name in ('LINEAGE.json', 'TRAINING-CLOSURE.json'):
        assert (work / 'resumed-hf' / name).is_file(), name
    assert list((work / 'resumed-hf').glob('provenance-*.json'))
    (work / 'result.json').write_text(json.dumps(dict(passed=True, commit=args.commit, environment=args.environment,
        processes=args.processes, byte_identical_resume=True, commands=len(commands)), indent=2))
    print(f'PASS: {work}')


if __name__ == '__main__':
    main()
