# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
"""Pinned Qwen3 codec. Encoding adds no special tokens or chat formatting."""
import json
import sys
from assets import DEFINED_IDS, load


def main():
    if sys.argv[1:] != ['serve']:
        raise ValueError('expected serve')
    codec = None
    for sequence, line in enumerate(sys.stdin, 1):
        request = json.loads(line)
        kind = request['kind']
        if request.get('protocol') != 1 or request.get('id') != sequence:
            raise ValueError('invalid protocol or request ID')
        if sequence == 1:
            if kind != 'serve':
                raise ValueError('expected serve')
            codec, _ = load(request.get('configuration', {}))
            import tokenizers
            result = {'runtime': {'python': sys.version.split()[0], 'tokenizers': tokenizers.__version__}}
        elif kind == 'encode':
            result = {'tokens': codec.encode(request.get('text', ''), add_special_tokens=False).ids}
        elif kind == 'decode':
            tokens = request.get('tokens', [])
            if any(type(t) is not int or not 0 <= t < DEFINED_IDS for t in tokens):
                raise ValueError('undefined Qwen3 token ID')
            result = {'text': codec.decode(tokens, skip_special_tokens=False)}
        else:
            raise ValueError('unexpected codec command')
        print(json.dumps(dict(kind=kind, protocol=1, id=sequence, **result)), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(json.dumps(dict(kind='error', protocol=1, error=str(error), error_class='configuration')), flush=True)
        sys.exit(1)
