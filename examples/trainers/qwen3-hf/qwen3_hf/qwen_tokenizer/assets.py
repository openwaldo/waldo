# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
"""Local-only, hash-pinned Qwen3 reference assets. No runtime downloads."""
import hashlib
import json
import os
from pathlib import Path
import pwd

LOCK = json.loads(Path(__file__).with_name('assets.lock.json').read_text())
CONFIGURATION = {name: entry['sha256'] for name, entry in LOCK['files'].items()}
VOCABULARY_SIZE = 151936  # Padded model embedding dimension, not tokenizer length.
DEFINED_IDS = 151669
SPECIAL_TOKENS = {'pad': 151643, 'bos': 151643, 'eos': 151645}


def cache_root():
    # HOME is a private per-attempt directory under WALDO. Resolve the operator's
    # account home instead; neither location nor HOME enters portable identity.
    return Path(pwd.getpwuid(os.getuid()).pw_dir) / '.cache/waldo-qwen3-tokenizer/sha256'


def verify(path, entry):
    if not path.is_file():
        raise ValueError(f'missing tokenizer cache entry: {path}; run setup.py explicitly')
    if path.stat().st_size != entry['bytes']:
        raise ValueError(f'tokenizer asset size mismatch: {path.name}')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry['sha256']:
        raise ValueError(f'tokenizer asset SHA-256 mismatch: {path.name}')
    return data


def verified_assets(configuration, root=None):
    if configuration != CONFIGURATION:
        raise ValueError('configuration must select exactly the pinned Qwen3 asset hashes')
    root = cache_root() if root is None else Path(root)
    return {name: verify(root / entry['sha256'], entry) for name, entry in LOCK['files'].items()}


def load(configuration, root=None):
    from tokenizers import Tokenizer
    assets = verified_assets(configuration, root)
    codec = Tokenizer.from_str(assets['tokenizer.json'].decode())
    config = json.loads(assets['tokenizer_config.json'])
    if codec.get_vocab_size(with_added_tokens=True) != DEFINED_IDS or max(codec.get_vocab().values()) != DEFINED_IDS - 1:
        raise ValueError('Qwen3 tokenizer vocabulary mismatch')
    if codec.token_to_id('<|endoftext|>') != SPECIAL_TOKENS['pad'] or codec.token_to_id('<|im_end|>') != SPECIAL_TOKENS['eos']:
        raise ValueError('Qwen3 special-token ID mismatch')
    if config.get('pad_token') != '<|endoftext|>' or config.get('eos_token') != '<|im_end|>':
        raise ValueError('Qwen3 special-token configuration mismatch')
    return codec, assets


def save_assets(directory):
    _, assets = load(CONFIGURATION)
    for name, data in assets.items():
        (directory / name).write_bytes(data)
