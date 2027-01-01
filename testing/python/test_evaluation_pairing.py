# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


COMPOSES = Path(__file__).resolve().parents[2] / "composes"


class EvaluationPairingTests(unittest.TestCase):
    def test_reordered_likelihood_rows(self):
        script = COMPOSES / "0004-small-simple-english" / "compare.py"
        rows = [
            {"index": i, "form": "explanation", "target_bytes": 10, "nll": i}
            for i in (1, 2)
        ]
        report = {"results": rows, "bits_per_byte": 1, "forms": {"explanation": {"bits_per_byte": 1}}}
        with tempfile.TemporaryDirectory() as tmp:
            aligned = Path(tmp) / "aligned.json"
            baseline = Path(tmp) / "baseline.json"
            args = [sys.executable, script, aligned, aligned, baseline, aligned, aligned, aligned]
            aligned.write_text(json.dumps(report))
            baseline.write_text(json.dumps(report))
            self.assertEqual(json.loads(subprocess.check_output(args))["paired_bootstrap_95"], [0, 0])
            baseline.write_text(json.dumps({**report, "results": rows[::-1]}))
            result = subprocess.run(args, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("row 1", result.stderr)
            self.assertFalse(result.stdout)

    def test_reordered_chat_results(self):
        root = COMPOSES / "0007-interaction-assistant-350m"
        suite = root / "suite.json"
        cases = json.loads(suite.read_text())
        rows = [
            {"prompt": case["prompt"], "result": {"text": case["expected"], "finish_reason": "eos"}}
            for case in cases
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            args = [sys.executable, root / "score.py", suite, path]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertEqual(json.loads(subprocess.check_output(args))["exact"], len(rows))
            rows[0], rows[1] = rows[1], rows[0]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            result = subprocess.run(args, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("row 1", result.stderr)
            self.assertFalse(result.stdout)
