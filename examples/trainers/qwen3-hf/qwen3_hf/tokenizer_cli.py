# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
"""Tiny byte codec for reference training; no downloaded tokenizer assets."""
import sys
from .wire import read, frame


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
