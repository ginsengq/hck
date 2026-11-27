"""«Золотые» регрессионные тесты на записанных ответах реальной модели (examples/replay).

Подставная модель проверяет логику на искусственных ответах; эти тесты прогоняют весь конвейер на
настоящих ответах Gemini из итоговых прогонов. Если правка кода сломает разбор реальных ответов,
привязку цитат, нарезку (теги запросов перестанут совпадать) или метрики — тест упадёт.
Сеть и ключ не нужны.
"""
from __future__ import annotations

import importlib.util
import json
import unittest
from datetime import datetime
from pathlib import Path

from req_review.clarify import load_answers
from req_review.config import Settings
from req_review.llm import LLMClient, LLMError
from req_review.loader import load_document
from req_review.pipeline import Reviewer
from req_review.report import RunMeta, render_markdown, to_json

ROOT = Path(__file__).resolve().parent.parent
REPLAY = ROOT / "examples" / "replay"
_spec = importlib.util.spec_from_file_location("score", ROOT / "eval" / "score.py")
score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score)


def _replay(doc_path: Path, record: str, answers=None):
    s = Settings("gemini", "replay", None, "https://replay.invalid", None, 0, 0.0, 30.0, 32768, 32768, None,
                 fallback_models=[], fast_models=[], hedge_after=0.0)
    llm = LLMClient(s, replay_dir=REPLAY / record)
    doc = load_document(doc_path)
    res = Reviewer(llm, log=lambda m: None, answers=answers).run(doc)
    now = datetime.now().astimezone()
    meta = RunMeta(now, now, llm.describe(), "test", "replay", doc_path.name, llm.stats, 7, True)
    return doc, res, llm, json.loads(to_json(doc, res, meta)), render_markdown(doc, res, meta)


class GoldenReplayTests(unittest.TestCase):
    def test_issued_document(self):
        doc, res, llm, rep, md = _replay(ROOT / "docs" / "requirements.md", "requirements")
        self.assertEqual(llm.stats.replayed, llm.stats.calls)        # ни одного обращения к сети
        self.assertEqual(len(res.requirements), 55)
        crit = [f for f in res.findings if f.unique and f.severity == "critical"]
        self.assertEqual(len(crit), 4)
        self.assertTrue(all(g.status == "PASS" for g in res.gate), [(g.code, g.status) for g in res.gate])
        self.assertEqual(len(res.questions), 12)
        exp = json.loads((ROOT / "eval" / "expected_defects.json").read_text(encoding="utf-8"))
        m = score.metrics(rep, exp)
        self.assertGreaterEqual(m["recall"], 0.89)
        self.assertEqual(m["critical_recall"], 1.0)
        self.assertEqual(m["grounded_share"], 1.0)
        self.assertIn("| ⚠️ Воспроизведение |", md)
        self.assertIn("**Оценка:** D (69/100)", md)                  # критичный дефект ограничивает оценку
        self.assertIn("→ в сводном списке [Q-01](#q-01)", md)

    def test_second_spec_and_answers_loop(self):
        _, res, _, rep, _ = _replay(ROOT / "examples" / "p2p-transfer.md", "p2p")
        exp = json.loads((ROOT / "eval" / "expected_p2p.json").read_text(encoding="utf-8"))
        m = score.metrics(rep, exp)
        self.assertGreaterEqual(m["recall"], 0.85)
        self.assertEqual(m["critical_recall"], 1.0)
        answers = load_answers(ROOT / "examples" / "requirements.answers.md")
        self.assertEqual(len(answers), 9)
        _, res2, _, _, md2 = _replay(ROOT / "docs" / "requirements.md", "requirements-answers", answers)
        self.assertIn("| Уточнения автора | учтено ответов: 9", md2)
        self.assertLess(sum(f.unique and f.severity == "critical" for f in res2.findings), 4)

    def test_missing_record_fails_clearly(self):
        s = Settings("gemini", "replay", None, "https://replay.invalid", None, 0, 0.0, 30.0, 32768, 32768, None)
        llm = LLMClient(s, replay_dir=REPLAY / "p2p")
        with self.assertRaisesRegex(LLMError, "нет ответа на запрос check_R-99"):
            llm.complete_json("s", "u", tag="check_R-99")


if __name__ == "__main__":
    unittest.main()
