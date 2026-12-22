# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit operator setup; never invoked by WALDO or the codec."""
import os
from pathlib import Path
import tempfile
import urllib.request
from assets import LOCK, cache_root, verify


def main():
    root = cache_root()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.download-', dir=root) as temporary:
        for name, entry in LOCK['files'].items():
            target = root / entry['sha256']
            if target.exists():
                verify(target, entry)
                continue
            path = Path(temporary) / name
            url = f"https://huggingface.co/{LOCK['repository']}/resolve/{LOCK['revision']}/{name}"
            with urllib.request.urlopen(url, timeout=60) as response, path.open('wb') as output:
                remaining = entry['bytes'] + 1
                while remaining:
                    chunk = response.read(min(65536, remaining))
                    if not chunk:
                        break
                    output.write(chunk)
                    remaining -= len(chunk)
                output.flush()
                os.fsync(output.fileno())
            verify(path, entry)
            path.chmod(0o444)
            os.replace(path, target)
    print(f'Verified Qwen3 tokenizer assets: {root}')


if __name__ == '__main__':
    main()
