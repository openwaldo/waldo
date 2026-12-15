# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2] / 'examples/trainers/qwen3-hf'
sys.path.insert(0, str(ROOT))
from qwen3_hf.qwen_tokenizer import assets


class AssetTests(unittest.TestCase):
    def test_verify_size_hash_and_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / 'asset'
            entry = {'bytes': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()}
            with self.assertRaisesRegex(ValueError, 'missing'):
                assets.verify(p, entry)
            p.write_bytes(b'ab')
            with self.assertRaisesRegex(ValueError, 'size'):
                assets.verify(p, entry)
            p.write_bytes(b'abd')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                assets.verify(p, entry)
            p.write_bytes(b'abc')
            self.assertEqual(assets.verify(p, entry), b'abc')

    def test_configuration_and_missing_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            for config in ({}, assets.CONFIGURATION | {'path': temp}, assets.CONFIGURATION | {'tokenizer.json': '0'*64}):
                with self.assertRaisesRegex(ValueError, 'configuration'):
                    assets.verified_assets(config, temp)
            with self.assertRaisesRegex(ValueError, 'missing'):
                assets.verified_assets(assets.CONFIGURATION, temp)

    def test_identity_is_hashes_not_cache(self):
        schema = json.loads((ROOT / 'qwen3_hf/qwen_tokenizer/configuration.json').read_text())
        self.assertEqual(set(schema['required']), set(assets.CONFIGURATION))
        self.assertFalse(schema['additionalProperties'])
        for name, digest in assets.CONFIGURATION.items():
            self.assertEqual(schema['properties'][name]['const'], digest)
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            fake = {'tokenizer.json': {'bytes': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()}}
            config = {'tokenizer.json': fake['tokenizer.json']['sha256']}
            for root in (first, second):
                (Path(root) / config['tokenizer.json']).write_bytes(b'abc')
            with patch.object(assets, 'LOCK', {'files': fake}), patch.object(assets, 'CONFIGURATION', config):
                self.assertEqual(assets.verified_assets(config, first), assets.verified_assets(config, second))

    @unittest.skipUnless(importlib.util.find_spec('tokenizers'), 'tokenizers environment unavailable')
    def test_real_assets_and_export(self):
        if not all((assets.cache_root() / e['sha256']).is_file() for e in assets.LOCK['files'].values()):
            self.skipTest('Qwen3 assets absent; run explicit setup')
        codec, original = assets.load(assets.CONFIGURATION)
        self.assertEqual(codec.decode(codec.encode('A small fox.', add_special_tokens=False).ids), 'A small fox.')
        with tempfile.TemporaryDirectory() as temp:
            assets.save_assets(Path(temp))
            for name, data in original.items():
                self.assertEqual((Path(temp) / name).read_bytes(), data)
            if importlib.util.find_spec('transformers'):
                from transformers import AutoTokenizer
                exported = AutoTokenizer.from_pretrained(temp, local_files_only=True, trust_remote_code=False)
                self.assertEqual(exported.encode('A small fox.', add_special_tokens=False), codec.encode('A small fox.', add_special_tokens=False).ids)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'), 'Qwen3 training environment unavailable')
class RecipeTests(unittest.TestCase):
    def test_schedule_and_defaults(self):
        from qwen3_hf.train_cli import defaults, learning_rate
        p = defaults('parameters', {})
        self.assertEqual(p['precision'], 'float32')
        self.assertEqual([learning_rate(p, i, 5) for i in range(5)], [p['learning_rate']]*5)
        p.update(lr_schedule='cosine', warmup_steps=2, learning_rate=1)
        self.assertEqual([learning_rate(p, i, 5) for i in range(5)], [.5, 1, 1, .5, 0])

    def test_vocabulary_and_special_mismatch(self):
        from qwen3_hf.train_cli import defaults, validate_tokenizer
        from transformers import Qwen3Config
        config = Qwen3Config(**defaults('architecture', {}))
        with self.assertRaisesRegex(ValueError, 'vocabulary'):
            validate_tokenizer(config, {'vocabulary_size': 151936})
        with self.assertRaisesRegex(ValueError, 'special-token'):
            validate_tokenizer(config, {'vocabulary_size': 259, 'eos_id': 1})
        config.vocab_size = 151936
        with self.assertRaisesRegex(ValueError, 'Qwen3'):
            validate_tokenizer(config, {'name': 'qwen3-pinned', 'vocabulary_size': 151936})
