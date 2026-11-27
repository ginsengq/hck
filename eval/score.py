"""Метрики качества агента по JSON-отчётам прогонов.

Использование:
    python eval/score.py reports/report.json                       # эталон по умолчанию
    python eval/score.py reports/p2p.json eval/expected_p2p.json   # второй эталон
    python eval/score.py reports/report.json --json metrics.json   # сохранить метрики
    python eval/score.py --stability run1.json run2.json [...]      # согласие прогонов между собой

Метрики (определения — в docs/METRICS.md):
* качество: полнота (recall) по эталону и по критичным дефектам, точность по эталону (доля
  уникальных замечаний, совпавших с эталоном), F1, согласие по серьёзности критичных дефектов;
* доказательность: доля замечаний с дословной цитатой, доля снятых самопроверкой и контролем качества;
* уточнение: число вопросов, доля с вариантами ответа и с предложением агента, покрытие
  критичных замечаний вопросами, доля эталонных дефектов, по которым задан вопрос;
* эффективность: время, запросы, переключения на резерв, токены, кэш, параллелизм;
* стабильность (--stability): доля совпадающих уникальных замечаний и вердиктов между прогонами.

Замечание совпадает с эталонным дефектом, если оно не отклонено, его места (цитаты или
требования) пересекаются со строками эталона и в тексте есть хотя бы одно ключевое слово;
для противоречий критерий должен быть из criteria_any. Это строгая, но приближённая метрика:
точность «по эталону» занижена — верные замечания вне эталона считаются промахами.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from req_review.scoring import MATCH_THRESHOLD, _sim  # noqa: E402

GROUNDED = {"exact", "fuzzy", "lines"}


def _lines_of(f: dict, reqs: dict) -> set[int]:
    out: set[int] = set()
    for e in f["evidence"]:
        if e.get("start"):
            out.update(range(e["start"], (e.get("end") or e["start"]) + 1))
    for rid in f["requirements"]:
        r = reqs.get(rid)
        if r:
            out.update(range(r["start"], r["end"] + 1))
    return out


def score(report: dict, expected: dict) -> dict:
    """Сопоставление с эталоном: какие эталонные дефекты найдены и какими замечаниями."""
    reqs = {r["id"]: r for r in report["requirements"]}
    findings = [f for f in report["findings"] if f.get("counted", f.get("status") != "rejected")]
    texts = {f["id"]: " ".join([f.get("title", ""), f.get("description", ""), f.get("recommendation", ""),
                                " ".join(e["quote"] for e in f["evidence"])]).lower() for f in findings}
    hits, matched = {}, set()
    for d in expected["defects"]:
        want = set(d.get("lines") or [])
        kws = [k.lower() for k in d["keywords"]]
        found = []
        for f in findings:
            if d.get("criteria_any") and f["criterion"] not in d["criteria_any"]:
                continue  # противоречие засчитывается, только если агент назвал его противоречием
            by_crit = f["criterion"] in d.get("criteria", [])
            by_lines = bool(want & _lines_of(f, reqs)) if want else by_crit
            if (by_lines or by_crit) and any(k in texts[f["id"]] for k in kws):
                found.append(f["id"])
        hits[d["id"]] = found
        matched.update(found)
    n = len(expected["defects"])
    crit = [d for d in expected["defects"] if d.get("critical")]
    return {
        "recall": sum(bool(v) for v in hits.values()) / n,
        "critical_recall": sum(bool(hits[d["id"]]) for d in crit) / max(1, len(crit)),
        "hits": hits,
        "matched_findings": matched,
        "findings": len(findings),
        "unique_findings": sum(1 for f in findings if not f.get("duplicate_of")),
        "unmatched_findings": len([f for f in findings if f["id"] not in matched]),
    }


def metrics(report: dict, expected: dict | None) -> dict:
    p = report["passport"]
    llm = p.get("llm", {})
    allf = report["findings"]
    counted = [f for f in allf if f.get("counted", f.get("status") != "rejected")]
    unique = [f for f in counted if not f.get("duplicate_of")]
    by_id = {f["id"]: f for f in allf}
    out: dict = {"file": p.get("file"), "model": p.get("model"), "segmentation": p.get("segmentation"),
                 "requirements": len(report["requirements"]), "unique_findings": len(unique),
                 "critical_findings": sum(f["severity"] == "critical" for f in unique),
                 "verdict_dev": (report.get("verdict") or {}).get("dev")}
    if expected:
        s = score(report, expected)
        # совпавшее замечание и его дубликаты — одно попадание: точность считаем по уникальным
        roots = {by_id[x].get("duplicate_of") or x for x in s["matched_findings"]}
        precision = len([f for f in unique if f["id"] in roots]) / max(1, len(unique))
        rec = s["recall"]
        crit_ref = [d for d in expected["defects"] if d.get("critical")]
        sev_ok = [d for d in crit_ref if any(by_id[x]["severity"] == "critical" for x in s["hits"][d["id"]])]
        found_crit = [d for d in crit_ref if s["hits"][d["id"]]]
        qs = report.get("questions") or []
        q_fids = {x for q in qs for x in q.get("finding_ids", [])}
        q_ref = [d for d, ids in s["hits"].items()
                 if ids and any((by_id[x].get("duplicate_of") or x) in q_fids or x in q_fids for x in ids)]
        out.update({
            "recall": round(rec, 3), "critical_recall": round(s["critical_recall"], 3),
            "precision_vs_reference": round(precision, 3),
            "f1": round(2 * rec * precision / (rec + precision), 3) if rec + precision else 0.0,
            "critical_severity_agreement": round(len(sev_ok) / max(1, len(found_crit)), 3),
            "reference_defects_with_question": round(len(q_ref) / max(1, len(expected["defects"])), 3),
            "missed": [d for d, v in s["hits"].items() if not v], "hits": s["hits"],
        })
    grounded = [f for f in counted if any(e.get("match") in GROUNDED for e in f["evidence"])]
    rejected = [f for f in allf if not f.get("counted", f.get("status") != "rejected")]
    out.update({
        "grounded_share": round(len(grounded) / max(1, len(counted)), 3),
        "rejected_share": round(len(rejected) / max(1, len(allf)), 3),
    })
    qs = report.get("questions") or []
    if qs or "questions" in report:
        crit_ids = {f["id"] for f in unique if f["severity"] == "critical"}
        q_fids = {x for q in qs for x in q.get("finding_ids", [])}
        out.update({
            "questions": len(qs), "questions_blocker": sum(q["priority"] == "blocker" for q in qs),
            "questions_with_options": round(sum(bool(q.get("options")) for q in qs) / max(1, len(qs)), 3),
            "questions_with_default": round(sum(bool(q.get("default")) for q in qs) / max(1, len(qs)), 3),
            "critical_covered_by_questions": round(len(crit_ids & q_fids) / max(1, len(crit_ids)), 3),
        })
    calls = (report.get("profile") or {}).get("calls") or []
    busy = sum(c.get("seconds", 0) for c in calls)
    wall = p.get("duration_s") or 0
    analytic = [c for c in calls if c.get("stage") in ("check", "set", "verify", "repair", "clarify") and c.get("ok")]
    lite = [c for c in analytic if "lite" in (c.get("model") or "")]
    inp = llm.get("input_tokens") or 0
    gate = (report.get("quality_gate") or {}).get("checks") or []
    out.update({
        "wall_s": wall, "llm_calls": llm.get("calls"), "http_requests": llm.get("http_requests"),
        "fallbacks": llm.get("fallbacks"), "hedges": llm.get("hedges"),
        "tokens_in": inp, "tokens_out": llm.get("output_tokens"), "tokens_thinking": llm.get("thinking_tokens"),
        "cache_share": round((llm.get("cached_tokens") or 0) / inp, 3) if inp else 0.0,
        "parallelism": round(busy / wall, 2) if wall else None,
        "lite_share_analytic": round(len(lite) / max(1, len(analytic)), 3),
        "quality_gate_pass": f"{sum(g['status'] == 'PASS' for g in gate)}/{len(gate)}" if gate else None,
    })
    return out


def stability(reports: list[dict], expected: dict | None = None) -> dict:
    """Согласие прогонов на одном документе: доля совпавших уникальных замечаний (как в --baseline) и,
    при наличии эталона, доля совпавших найденных эталонных дефектов — она устойчива к тому, что модель
    по-разному формулирует и дробит одно и то же замечание."""
    found = [{d for d, ids in score(r, expected)["hits"].items() if ids} for r in reports] if expected else None
    def uniq(r):
        return [f for f in r["findings"] if f.get("counted", f.get("status") != "rejected")
                and not f.get("duplicate_of")]

    pairs = []
    for (ia, a), (ib, b) in combinations(enumerate(reports), 2):
        fa, fb = uniq(a), uniq(b)
        cand = []
        for i, x in enumerate(fa):
            xe = " ".join(e["quote"] for e in x["evidence"])
            for j, y in enumerate(fb):
                s = (0.45 * _sim(xe, " ".join(e["quote"] for e in y["evidence"]))
                     + 0.35 * _sim(x["title"], y["title"]) + 0.2 * (x["criterion"] == y["criterion"]))
                if s >= MATCH_THRESHOLD:
                    cand.append((s, i, j))
        ui, uj, m = set(), set(), 0
        for _s, i, j in sorted(cand, reverse=True):
            if i not in ui and j not in uj:
                ui.add(i), uj.add(j)
                m += 1
        union = len(fa) + len(fb) - m
        crit_a = {i for i, f in enumerate(fa) if f["severity"] == "critical"}
        pairs.append({"a": a["passport"].get("started", "?")[:19], "b": b["passport"].get("started", "?")[:19],
                      "findings_a": len(fa), "findings_b": len(fb), "matched": m,
                      "jaccard": round(m / union, 3) if union else 1.0,
                      "same_verdict": (a.get("verdict") or {}).get("dev") == (b.get("verdict") or {}).get("dev"),
                      "same_segmentation": [r["start"] for r in a["requirements"]]
                      == [r["start"] for r in b["requirements"]],
                      "critical_a_reproduced": round(len(crit_a & ui) / max(1, len(crit_a)), 3)})
        if found:
            ua = found[ia] | found[ib]
            pairs[-1]["reference_jaccard"] = round(len(found[ia] & found[ib]) / len(ua), 3) if ua else 1.0
    out = {"pairs": pairs, "mean_jaccard": round(sum(p["jaccard"] for p in pairs) / max(1, len(pairs)), 3)}
    if found:
        out["mean_reference_jaccard"] = round(sum(p["reference_jaccard"] for p in pairs) / max(1, len(pairs)), 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Метрики агента по JSON-отчётам")
    ap.add_argument("report", nargs="?")
    ap.add_argument("expected", nargs="?", default=str(Path(__file__).with_name("expected_defects.json")))
    ap.add_argument("--json", dest="json_out", help="записать метрики в JSON")
    ap.add_argument("--stability", nargs="+", metavar="REPORT", help="сравнить прогоны между собой")
    ap.add_argument("--expected", dest="expected_opt", help="эталон для --stability (согласие по эталонным дефектам)")
    a = ap.parse_args()
    if a.stability:
        exp = json.loads(Path(a.expected_opt).read_text(encoding="utf-8")) if a.expected_opt else None
        res = stability([json.loads(Path(x).read_text(encoding="utf-8")) for x in a.stability], exp)
        for p in res["pairs"]:
            print(f"{p['a']} ↔ {p['b']}: совпало {p['matched']} из {p['findings_a']}/{p['findings_b']} "
                  f"(Jaccard {p['jaccard']:.0%}); критичные воспроизведены {p['critical_a_reproduced']:.0%}; "
                  f"вердикт {'тот же' if p['same_verdict'] else 'другой'}; нарезка "
                  f"{'та же' if p['same_segmentation'] else 'другая'}"
                  + (f"; эталонные дефекты совпали {p['reference_jaccard']:.0%}" if "reference_jaccard" in p else ""))
        print(f"\nсредний Jaccard замечаний: {res['mean_jaccard']:.0%}"
              + (f"; по эталонным дефектам: {res['mean_reference_jaccard']:.0%}" if "mean_reference_jaccard" in res
                 else ""))
        out = res
    else:
        if not a.report:
            ap.error("укажите JSON отчёта или --stability")
        rep = json.loads(Path(a.report).read_text(encoding="utf-8"))
        exp = json.loads(Path(a.expected).read_text(encoding="utf-8")) if a.expected else None
        out = metrics(rep, exp)
        titles = {d["id"]: d["title"] for d in exp["defects"]}
        for k, v in out["hits"].items():
            print(f"{'+' if v else '-'} {k} {titles[k][:80]:<80} {', '.join(v[:6])}")
        print(f"\nКачество:      recall {out['recall']:.0%} · критичные {out['critical_recall']:.0%} · "
              f"точность по эталону {out['precision_vs_reference']:.0%} · F1 {out['f1']:.0%} · "
              f"серьёзность критичных совпала {out['critical_severity_agreement']:.0%}")
        print(f"Доказательность: с дословной цитатой {out['grounded_share']:.0%} · снято самопроверкой и "
              f"контролем {out['rejected_share']:.0%} · контроль качества {out['quality_gate_pass']}")
        if "questions" in out:
            print(f"Уточнение:     вопросов {out['questions']} (блокирующих {out['questions_blocker']}) · "
                  f"с вариантами {out['questions_with_options']:.0%} · с предложением "
                  f"{out['questions_with_default']:.0%} · критичные покрыты {out['critical_covered_by_questions']:.0%}"
                  f" · эталонных дефектов с вопросом {out['reference_defects_with_question']:.0%}")
        print(f"Эффективность: {out['wall_s']} с · запросов {out['llm_calls']} (HTTP {out['http_requests']}, "
              f"резерв {out['fallbacks']}, дубли {out['hedges']}) · токены {out['tokens_in']}/{out['tokens_out']}"
              f" (+{out['tokens_thinking']} размышления) · кэш {out['cache_share']:.0%} · параллелизм "
              f"{out['parallelism']}× · lite в аналитике {out['lite_share_analytic']:.0%}")
        out.pop("hits")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=2, default=list), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
