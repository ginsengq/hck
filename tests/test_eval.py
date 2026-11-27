"""Тест скрипта метрик eval/score.py на отчёте подставной модели."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from req_review.llm import LLMStats
from req_review.pipeline import Reviewer
from req_review.report import RunMeta, to_json

from test_pipeline import FakeLLM, _doc

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("score", ROOT / "eval" / "score.py")
score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score)


class EvalMetricsTests(unittest.TestCase):
    def test_metrics_and_stability(self):
        with tempfile.TemporaryDirectory() as t:
            doc = _doc(Path(t))
            res = Reviewer(FakeLLM(), batch_size=3, log=lambda m: None).run(doc)
        now = datetime.now().astimezone()
        rep = json.loads(to_json(doc, res, RunMeta(now, now, "m", "v", "c", "f", LLMStats(), 3, True)))
        expected = {"defects": [
            {"id": "X1", "title": "«быстро» неизмеримо", "lines": [5], "keywords": ["быстро"], "critical": True},
            {"id": "X2", "title": "нет требований к логированию", "lines": [2], "keywords": ["лог"]}]}
        m = score.metrics(rep, expected)
        self.assertEqual((m["recall"], m["critical_recall"]), (0.5, 1.0))
        self.assertEqual(m["missed"], ["X2"])
        self.assertEqual(m["critical_severity_agreement"], 1.0)   # D-001 — критичное
        self.assertTrue(0 < m["precision_vs_reference"] < 1)
        self.assertEqual(m["grounded_share"], 1.0)
        self.assertEqual((m["questions"], m["questions_blocker"], m["critical_covered_by_questions"]), (2, 1, 1.0))
        st = score.stability([rep, rep], expected)
        self.assertEqual((st["mean_jaccard"], st["mean_reference_jaccard"]), (1.0, 1.0))
        self.assertTrue(st["pairs"][0]["same_segmentation"] and st["pairs"][0]["same_verdict"])


if __name__ == "__main__":
    unittest.main()
