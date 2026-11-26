"""Офлайн-тесты конвейера с подставной моделью (без сети и ключей).

Запуск: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from req_review import cli, heuristics
from req_review.config import Settings
from req_review.llm import LLMStats, LLMTruncated, parse_json
from req_review.loader import load_document
from req_review.pipeline import Reviewer

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = """\
# Тестовый документ

## Функциональные требования
* **Ф-1.** Пользователь задаёт порог от 1 000 до 1 000 000 ₸ включительно.
* **Ф-2.** Система быстро отправляет уведомление и т.д.

## Критерии приемки

| Условие | Действие | Результат |
| :--- | :--- | :--- |
| Порог 50 000 ₸ | Покупка 1 500 ₸ | Один push |
| | | |
"""


class FakeLLM:
    """Отвечает по типу задачи из промпта; ведёт журнал вызовов."""

    def __init__(self, truncate_first_check: bool = False, drop_from_check: str | None = None):
        self.stats = LLMStats()
        self.calls: list[str] = []
        self.truncate_first_check = truncate_first_check
        self.drop_from_check = drop_from_check

    def describe(self) -> str:
        return "Fake · `fake-model`"

    def routing(self) -> str:
        return "одна модель на все этапы"

    def complete_json(self, system: str, user: str, tag: str = "", **kw) -> dict:
        self.stats.calls += 1
        self.calls.append(tag)
        if "Задача: нарезка" in user:
            return {"requirements": [
                {"doc_id": "**Ф-1.**", "lines": [4, 4], "kind": "functional", "summary": "Порог от 1000 до 1000000",
                 "quote": "Пользователь задаёт порог от 1000 до 1 000 000 ₸ включительно"},
                {"doc_id": "Ф-2", "lines": "5", "kind": "functional", "summary": "Быстрая отправка",
                 "quote": "Система быстро отправляет уведомление и т.д."},
                {"doc_id": None, "lines": [11, 11], "kind": "acceptance", "summary": "Push при достижении",
                 "quote": "Порог 50 000 ₸ | Покупка 1 500 ₸ | Один push"},
                {"doc_id": None, "lines": [99, 99], "kind": "functional", "summary": "Галлюцинация",
                 "quote": "Этого текста в документе нет совсем никак"},
            ]}
        if "Задача: проверить каждое" in user:
            ids = re.search(r"для каждого требования пакета: (.+)\.$", user).group(1).split(", ")
            if self.truncate_first_check and len(ids) > 1:
                self.truncate_first_check = False
                raise LLMTruncated("обрезано")
            out = []
            for rid in ids:
                if rid == self.drop_from_check:
                    self.drop_from_check = None
                    continue
                issues = []
                if rid == "R-02":
                    issues = [
                        {"criterion": "VER", "severity": "critical", "title": "Неизмеримое «быстро»",
                         "description": "Нет числового порога времени.",
                         "evidence": [{"quote": "Система быстро отправляет уведомление", "lines": [5, 5]}],
                         "related": ["R-1"], "recommendation": "Указать срок, например 60 с."},
                        {"criterion": "Полнота", "severity": "major", "title": "Открытый перечень",
                         "description": "«и т.д.» не определяет состав.",
                         "evidence": [{"quote": "выдуманная цитата которой нет", "lines": [5, 5]}],
                         "recommendation": "Перечислить явно."},
                    ]
                if rid == "R-03":
                    issues = [{"criterion": "CNS", "severity": "critical", "title": "Тот же дефект",
                               "description": "Дубль.", "evidence": [], "related": ["R-02"],
                               "recommendation": "—"}]
                out.append({"id": rid, "assessment": {"FEA": "na"}, "issues": issues,
                            "rewrite": "Новая формулировка" if issues else None})
            return {"results": out}
        if "Задача: проверить набор" in user:
            return {"assessment": [{"criterion": "S-RNK", "status": "issue", "comment": "Нет приоритетов"},
                                   {"criterion": "Полнота набора", "status": "ok", "comment": "ок"}],
                    "issues": [{"criterion": "S-CMP", "severity": "major", "title": "Пустая строка таблицы",
                                "description": "Строка критериев пуста.",
                                "evidence": [{"quote": "| | | |", "lines": [12, 12]}],
                                "requirements": ["R-03"], "recommendation": "Заполнить или удалить."}]}
        if "Задача: самопроверка" in user:
            ids = re.findall(r"^(D-\d{3}) \|", user, re.M)
            verdicts = []
            for i in ids:
                v = {"id": i, "verdict": "confirm", "severity": None, "duplicate_of": None, "reason": "ок"}
                if i == "D-002":
                    v["verdict"] = "reject"
                if i == "D-003":
                    v["duplicate_of"] = "D-001"
                    v["severity"] = "major"
                verdicts.append(v)
            return {"verdicts": verdicts}
        if "Задача: подготовить итог" in user:
            return {"summary": "Итог.", "dev_rationale": "Есть D-001.", "test_rationale": "Есть D-001.",
                    "top_fixes": [{"action": "Уточнить срок", "finding_ids": ["D-001", "D-999"]}]}
        raise AssertionError("неизвестный промпт: " + user[:60])


def _doc(tmp: Path, text: str = SAMPLE, name: str = "req.md"):
    p = tmp / name
    p.write_text(text, encoding="utf-8")
    return load_document(p)


class LoaderTests(unittest.TestCase):
    def test_locate_and_sections(self):
        with tempfile.TemporaryDirectory() as t:
            d = _doc(Path(t))
            self.assertEqual(d.title, "Тестовый документ")
            self.assertEqual(d.locate("Система быстро отправляет").match, "exact")
            loc = d.locate("Пользователь задаёт порог от 1000 до 1000000 ₸")
            self.assertEqual((loc.start, loc.match), (4, "exact"))
            self.assertEqual(d.locate("совсем другой текст, которого нет").match, "none")
            self.assertIn("Функциональные требования", d.line(4).section)
            self.assertEqual(d.ref(4), "строка 4 (Тестовый документ › Функциональные требования)")

    def test_real_requirements_document(self):
        d = load_document(ROOT / "docs" / "requirements.md")
        self.assertEqual(d.title, "Уведомление о расходах по карте")
        self.assertEqual(d.locate("Для чужой карты возвращается 404").start, 189)
        rules = {(s.rule, s.start) for s in heuristics.scan(d)}
        self.assertIn(("empty_cell", 91), rules)          # пустой блок согласующих
        self.assertIn(("placeholder", 108), rules)        # Prod: —
        self.assertIn(("time", 23), rules)                # «в момент покупки»

    def test_parse_json(self):
        self.assertEqual(parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_json('Вот ответ: {"a": [1]} спасибо'), {"a": [1]})
        with self.assertRaises(ValueError):
            parse_json("нет json")


class StructureTests(unittest.TestCase):
    def test_extract_ranges_split_on_headings(self):
        d = load_document(ROOT / "docs" / "requirements.md")
        ranges = Reviewer._extract_ranges(d)
        self.assertGreater(len(ranges), 1)
        self.assertEqual(ranges[0][0], 1)
        self.assertEqual(ranges[-1][1], d.line_count)
        for (a, b), (c, _) in zip(ranges, ranges[1:]):
            self.assertEqual(b + 1, c)                     # без дыр и перекрытий
            self.assertTrue(d.line(c).is_heading)          # режем по заголовкам

    def test_verify_groups_keep_related_findings_together(self):
        from req_review.pipeline import Evidence, Finding

        def f(i, reqs, line):
            return Finding(f"D-{i:03d}", "requirement", reqs, "CNS", "major", "t", "d",
                           [Evidence("q", line, line, "exact")], "r")
        fs = [f(1, ["R-01"], 10), f(2, ["R-02"], 20), f(3, ["R-03", "R-01"], 30), f(4, ["R-04"], 20),
              f(5, ["R-05"], 50)]
        groups = Reviewer._verify_groups(fs, limit=2)
        where = {x.id: i for i, g in enumerate(groups) for x in g}
        self.assertEqual(where["D-001"], where["D-003"])   # общее требование R-01
        self.assertEqual(where["D-002"], where["D-004"])   # общая строка 20
        self.assertTrue(all(len(g) <= 2 for g in groups))
        self.assertEqual(sorted(where), [x.id for x in fs])


class DedupeTests(unittest.TestCase):
    def test_premerge_mutual_contradiction(self):
        from req_review.pipeline import Evidence, Finding

        def f(i, reqs, crit, lines):
            return Finding(f"D-{i:03d}", "requirement", reqs, crit, "critical", "t", "d",
                           [Evidence("q", a, a, "exact") for a in lines], "r")
        fs = [f(1, ["R-12", "R-13"], "CNS", [39, 40]), f(2, ["R-13", "R-12"], "CNS", [40]),
              f(3, ["R-13", "R-12"], "CMP", [40]), f(4, ["R-13"], "CNS", [40])]
        Reviewer._premerge_duplicates(fs)
        self.assertEqual([x.duplicate_of for x in fs], [None, "D-001", None, None])


class SeverityPolicyTests(unittest.TestCase):
    def test_floor_and_cap(self):
        from req_review.criteria import apply_severity_policy as p
        self.assertEqual(p("CNS", "minor"), "major")      # противоречие не бывает косметикой
        self.assertEqual(p("CNS", "critical"), "critical")
        self.assertEqual(p("TRC", "critical"), "minor")   # нет идентификатора — не блокер
        self.assertEqual(p("VER", "minor"), "minor")      # остальные критерии не трогаем


class PipelineTests(unittest.TestCase):
    def run_review(self, **kw):
        with tempfile.TemporaryDirectory() as t:
            doc = _doc(Path(t))
            llm = FakeLLM(**kw)
            res = Reviewer(llm, batch_size=3, log=lambda m: None).run(doc)
            return doc, llm, res

    def test_full_flow(self):
        doc, llm, res = self.run_review()
        self.assertEqual([r.id for r in res.requirements], ["R-01", "R-02", "R-03"])
        self.assertEqual(res.requirements[0].doc_id, "Ф-1")
        self.assertTrue(any("не найдено" in w for w in res.warnings))  # галлюцинация отброшена
        f = {x.id: x for x in res.findings}
        self.assertEqual(f["D-001"].criterion, "VER")
        self.assertEqual(f["D-001"].requirements, ["R-02", "R-01"])
        self.assertEqual(f["D-002"].criterion, "CMP")                 # «Полнота» → CMP
        self.assertEqual(f["D-002"].status, "rejected")
        self.assertEqual(f["D-002"].evidence[-1].match, "requirement")  # цитата не найдена → место требования
        self.assertEqual(f["D-003"].duplicate_of, "D-001")
        self.assertEqual((f["D-003"].severity, f["D-003"].original_severity), ("major", "critical"))
        self.assertEqual(f["D-004"].scope, "set")
        self.assertEqual(res.synthesis.dev, "Нет")
        self.assertEqual(res.synthesis.top_fixes[0]["finding_ids"], ["D-001"])
        self.assertIn("FEA", res.req_results["R-01"].na)
        sv = {v.criterion: v.status for v in res.set_verdicts}
        self.assertEqual(sv["S-RNK"], "issue")
        self.assertEqual(sv["S-CMP"], "issue")   # есть существенное замечание к набору
        self.assertEqual(sv["S-FEA"], "unknown")

    def test_truncated_batch_is_split(self):
        _, llm, res = self.run_review(truncate_first_check=True)
        self.assertEqual(sum(t.startswith("check_") for t in llm.calls), 3)
        self.assertTrue(all(rr.checked for rr in res.req_results.values()))

    def test_missing_result_is_retried(self):
        _, llm, res = self.run_review(drop_from_check="R-03")
        self.assertIn("check_R-03", llm.calls)
        self.assertTrue(res.req_results["R-03"].checked)


class CliTests(unittest.TestCase):
    def test_cli_writes_reports(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            doc_path = tmp / "req.md"
            doc_path.write_text(SAMPLE, encoding="utf-8")
            out = tmp / "out" / "report.md"
            settings = Settings("gemini", "fake-model", "k", "http://x", None, 0, 0, 1, 100, 100, None)
            with mock.patch.object(cli, "load_settings", return_value=settings), \
                    mock.patch.object(cli, "LLMClient", return_value=FakeLLM()), \
                    mock.patch("sys.stderr"):
                code = cli.main([str(doc_path), str(out)])
            self.assertEqual(code, 0)
            md = out.read_text(encoding="utf-8")
            for part in ("## 1. Паспорт прогона", "## 2. Нарезка требований", "## 3. Проверка каждого требования",
                         "## 4. Проверка набора требований", "## 5. Сводка", "## 6. Итог",
                         "Приложение В. Замечания, отклонённые самопроверкой", "| R-03 |",
                         "строка 5 (Тестовый документ › Функциональные требования)"):
                self.assertIn(part.replace("| R-03 |", "[R-03](#r-03)"), md)
            data = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(len(data["requirements"]), 3)
            self.assertEqual(data["verdict"]["dev"], "Нет")


if __name__ == "__main__":
    unittest.main()
