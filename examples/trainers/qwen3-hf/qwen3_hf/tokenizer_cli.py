# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
"""Tiny byte codec for reference training; no downloaded tokenizer assets."""
import sys
from .wire import read, frame



def save_assets(directory, context):
    """Publish byte-equivalent HF assets, without registering special literals."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    # GPT-2 ByteLevel's reversible byte-to-Unicode alphabet, indexed by byte.
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    mapping = {b: chr(b) for b in visible}
    missing = [b for b in range(256) if b not in mapping]
    mapping.update({b: chr(256 + i) for i, b in enumerate(missing)})
    vocab = {'<pad>': 0, '<bos>': 1, '<eos>': 2} | {mapping[b]: b + 3 for b in range(256)}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.save(str(directory / 'tokenizer.json'))
    import json
    (directory / 'tokenizer_config.json').write_text(json.dumps(
        dict(tokenizer_class='PreTrainedTokenizerFast', model_max_length=context)) + '\n')


def main():
    if sys.argv[1:] != ['serve']:
        raise ValueError('expected serve')
    sequence = 1
    while (request := read(allow_eof=True)) is not None:
        kind = request['kind']
        if request.get('protocol') != 1 or request.get('id') != sequence:
            raise ValueError('invalid protocol or request ID')
        if sequence == 1:
            if kind != 'serve' or request.get('configuration', {}) != {}:
                raise ValueError('expected empty byte codec configuration')
            result = dict(runtime={'python': sys.version.split()[0], 'byte-codec': '1'})
        elif kind == 'encode':
            result = dict(tokens=[b + 3 for b in request.get('text', '').encode('utf-8')])
        elif kind == 'decode':
            tokens = request.get('tokens', [])
            if any(type(t) is not int or not 0 <= t < 259 for t in tokens):
                raise ValueError('invalid token')
            result = dict(text=bytes(t - 3 for t in tokens if t >= 3).decode('utf-8', errors='replace'))
        else:
            raise ValueError('unexpected codec command')
        frame(kind, id=sequence, **result)
        sequence += 1


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        frame('error', error=str(error), error_class='configuration')
        sys.exit(1)
