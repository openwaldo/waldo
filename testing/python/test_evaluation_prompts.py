# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


COMPOSES = Path(__file__).resolve().parents[2] / "composes"


@unittest.skipUnless(os.name == "posix" and shutil.which("bash") and shutil.which("jq"), "requires bash and jq")
class EvaluationPromptTests(unittest.TestCase):
    def test_one_chat_per_suite_preserves_prompt_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Capture chat input without opening a model. Explicit run IDs skip summary.
            go = root / "go"
            go.write_text("""#!/bin/sh
set -eu
echo "$@" >> calls
jq -c '{prompt: ., result: {text: "test", tokens: 1, finish_reason: "eos"}}'
""")
            go.chmod(0o755)
            env = dict(os.environ, PATH=directory + os.pathsep + os.environ["PATH"])
            suite = [{"prompt": 'first line\n"second line"'}, {"prompt": "café"}]
            (root / "suite.json").write_text(json.dumps(suite))
            for rung, args in [
                ("0001", ["results.jsonl", "0.8", "42"]),
                ("0007", ["suite.json", "results.jsonl"]),
            ]:
                with self.subTest(rung=rung):
                    script, = COMPOSES.glob(f"{rung}-*/evaluate.sh")
                    (root / "calls").write_text("")
                    subprocess.run(
                        ["bash", str(script), "model", *args, "run", "12"],
                        cwd=root, env=env, check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    )
                    call, = (root / "calls").read_text().splitlines()
                    self.assertIn("--prompts", call.split())
                    self.assertIn("--checkpoint-step 12", call)
                    self.assertEqual("--raw" in call.split(), rung == "0001")
                    lines = (root / "results.jsonl").read_text().splitlines()
                    prompts = [json.loads(line)["prompt"] for line in lines]
                    if rung == "0001":
                        self.assertEqual(len(prompts), 8)
                        self.assertEqual(prompts[0], "ROMEO:\n")
                    else:
                        self.assertEqual(prompts, [row["prompt"] for row in suite])
