# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference application protocol and committed-step resume regressions."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2] / 'examples/trainers/qwen3-hf'


class CodecTests(unittest.TestCase):
    def test_roundtrip(self):
        requests = [dict(kind='serve', configuration={}), dict(kind='encode', text='hello café'),
                    dict(kind='decode', tokens=[b + 3 for b in 'hello café'.encode()])]
        data = ''.join(json.dumps(r | dict(protocol=1, id=i)) + '\n' for i, r in enumerate(requests, 1))
        p = subprocess.run([sys.executable, '-E', '-s', '-m', 'qwen3_hf.tokenizer_cli', 'serve'],
                           cwd=ROOT, input=data, text=True, capture_output=True, check=True)
        frames = [json.loads(line) for line in p.stdout.splitlines()]
        self.assertEqual(frames[1]['tokens'], [b + 3 for b in 'hello café'.encode()])
        self.assertEqual(frames[2]['text'], 'hello café')


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'), 'Qwen3 torch/transformers environment unavailable')
class TrainerTests(unittest.TestCase):
    def invoke(self, command, frames, stop=None):
        env = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'}
        with tempfile.TemporaryFile(mode='w+') as errors:
            p = subprocess.Popen([sys.executable, '-E', '-s', '-m', 'qwen3_hf.train_cli', command],
                                 cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, text=True, env=env)
            try:
                for frame in frames:
                    p.stdin.write(json.dumps(dict(protocol=1, **frame)) + '\n')
                p.stdin.close()
                responses = []
                for line in p.stdout:
                    response = json.loads(line)
                    responses.append(response)
                    if stop and response.get('event', {}).get('kind') == 'checkpoint' and response['event']['step'] == stop:
                        p.terminate()
                        break
                p.wait(timeout=60)
                errors.seek(0)
                self.assertTrue(stop or p.returncode == 0, errors.read())
                self.assertFalse(any(r['kind'] == 'error' for r in responses), responses)
                return responses
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
                p.stdout.close()

    def test_exported_codec_matches_bytes(self):
        sys.path.insert(0, str(ROOT))
        from qwen3_hf.tokenizer_cli import save_assets
        from transformers import AutoTokenizer
        with tempfile.TemporaryDirectory() as temp:
            save_assets(Path(temp), 512)
            tokenizer = AutoTokenizer.from_pretrained(temp, trust_remote_code=False, local_files_only=True)
            for text in ('', 'hello café', '<pad><bos><eos>', '你好\n🙂'):
                self.assertEqual(tokenizer.encode(text, add_special_tokens=False), [b + 3 for b in text.encode()])
                self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_resolve_portable(self):
        values = []
        for world in (1, 2):
            request = dict(kind='resolve', architecture={}, parameters={'external_trainer_parameters': {}},
                           data={'batch_size': 4}, world={'world_size': world})
            values.append(self.invoke('resolve', [request])[0])
        self.assertEqual(values[0]['parameters'], values[1]['parameters'])
        self.assertEqual(values[1]['batch']['accumulation_steps'], 2)

    def test_resume_and_evaluate(self):
        self.check_resume('final', 0.0003)

    def test_resume_preserves_earliest_best_and_padding(self):
        self.check_resume('best', 0.0)

    def check_resume(self, selection, rate):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            params = self.invoke('resolve', [dict(kind='resolve', architecture={}, parameters={'external_trainer_parameters': {}},
                data={'batch_size': 2}, world={'world_size': 1})])[0]['parameters']
            params['external_trainer_parameters']['learning_rate'] = rate
            begin = dict(parameters=params, data=dict(batch_size=2, steps=4, checkpoint_every=1, evaluate_every=1, artifact_selection=selection),
                architecture={'attention_dropout': 0.1}, tokenizer={'vocabulary_size': 259}, world={'world_size': 1},
                determinism='required', initialization=None, resume=None)
            records = [dict(kind='record', record=dict(ordinal=i, tokens=[1, 3+i, 5, 7, 2], loss_mask=[True]*4, consumption={'test': 4})) for i in range(8)]
            records[-1]['record']['loss_mask'] = [False] * 4
            records[-1]['record']['consumption'] = {}
            evaluation = dict(kind='evaluation_record', record=dict(tokens=[1, 5, 7, 2], loss_mask=[True]*3, text_bytes=3))
            def frames(name, start=0):
                begin['paths'] = {k: str(root / name / k) for k in ('artifacts', 'checkpoints', 'scratch')}
                return [dict(kind='begin', begin=begin), evaluation, *records[start:], dict(kind='end')]
            control = self.invoke('train', frames('control'))[-1]['complete']
            prefix = self.invoke('train', frames('resume'), stop=2)
            checkpoint = prefix[-1]['event']['checkpoint']
            paths = {a['path']: str(root / 'resume/checkpoints' / a['path']) for a in checkpoint['artifacts']}
            history = json.loads(Path(next(v for k,v in paths.items() if k.endswith('history.json'))).read_text())
            begin['resume'] = dict(step=2, tokens=16, paths=paths, checkpoint_manifest={'consumption': history['consumption']})
            resumed = self.invoke('train', frames('resume', 4))[-1]['complete']
            self.assertEqual((root / 'control/artifacts/model.safetensors').read_bytes(), (root / 'resume/artifacts/model.safetensors').read_bytes())
            self.assertEqual(control['evaluations'], resumed['evaluations'])
            self.assertEqual(resumed['consumed_tokens'], 28)
            self.assertEqual(resumed['selected_checkpoint']['step'], 1 if rate == 0 else 4)
            begin['resume'] = None
            begin['initialization'] = {'path': str(root / 'resume/artifacts/model.safetensors')}
            result = self.invoke('evaluate', [dict(kind='begin', begin=begin), evaluation, dict(kind='end')])[0]['evaluation']
            self.assertEqual(result['step'], 0)
            self.assertAlmostEqual(result['loss'], resumed['artifact_evaluation']['loss'])


if __name__ == '__main__':
    unittest.main()
