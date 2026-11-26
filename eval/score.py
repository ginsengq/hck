"""Регрессионная оценка отчёта: какую долю эталонных дефектов нашёл агент.

Использование:
    python eval/score.py reports/report.json [eval/expected_defects.json]

Замечание считается совпавшим с эталонным дефектом, если оно не отклонено самопроверкой,
его места (цитаты или требования) пересекаются со строками эталона и в тексте замечания
есть хотя бы одно ключевое слово эталона. Это приближённая метрика полноты (recall);
точность (precision) по-прежнему нужно смотреть глазами.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def score(report: dict, expected: dict) -> dict:
    reqs = {r["id"]: r for r in report["requirements"]}
    findings = [f for f in report["findings"] if f.get("counted", f.get("status") != "rejected")]

    def lines_of(f: dict) -> set[int]:
        out: set[int] = set()
        for e in f["evidence"]:
            if e["start"]:
                out.update(range(e["start"], e["end"] + 1))
        for rid in f["requirements"]:
            r = reqs.get(rid)
            if r:
                out.update(range(r["start"], r["end"] + 1))
        return out

    texts = {f["id"]: " ".join([f["title"], f["description"], f["recommendation"],
                                " ".join(e["quote"] for e in f["evidence"])]).lower() for f in findings}
    hits, matched_findings = {}, set()
    for d in expected["defects"]:
        want_lines = set(d.get("lines") or [])
        kws = [k.lower() for k in d["keywords"]]
        found = []
        for f in findings:
            if d.get("criteria_any") and f["criterion"] not in d["criteria_any"]:
                continue  # для противоречий засчитываем только замечания о противоречии/корректности
            by_crit = f["criterion"] in d.get("criteria", [])
            by_lines = bool(want_lines & lines_of(f)) if want_lines else by_crit
            if (by_lines or by_crit) and any(k in texts[f["id"]] for k in kws):
                found.append(f["id"])
        hits[d["id"]] = found
        matched_findings.update(found)
    n = len(expected["defects"])
    crit = [d for d in expected["defects"] if d.get("critical")]
    return {
        "recall": sum(bool(v) for v in hits.values()) / n,
        "critical_recall": sum(bool(hits[d["id"]]) for d in crit) / max(1, len(crit)),
        "hits": hits,
        "findings": len(findings),
        "unique_findings": sum(1 for f in findings if not f.get("duplicate_of")),
        "unmatched_findings": len([f for f in findings if f["id"] not in matched_findings]),
    }


def main() -> int:
    rep = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    exp_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name("expected_defects.json")
    exp = json.loads(exp_path.read_text(encoding="utf-8"))
    s = score(rep, exp)
    titles = {d["id"]: d["title"] for d in exp["defects"]}
    for k, v in s["hits"].items():
        print(f"{'+' if v else '-'} {k} {titles[k][:80]:<80} {', '.join(v[:6])}")
    p = rep["passport"]
    print(f"\nrecall {s['recall']:.0%} · critical recall {s['critical_recall']:.0%} · "
          f"findings {s['findings']} (unique {s['unique_findings']}, not in reference {s['unmatched_findings']})")
    llm = p["llm"]
    print(f"calls {llm['calls']} · wall {p.get('duration_s', '?')} s · tokens in {llm['input_tokens']} "
          f"out {llm['output_tokens']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
