"""JSON Schema ответов модели для каждого этапа (structured output).

Схема передаётся провайдеру, который поддерживает структурированный вывод (Gemini
responseJsonSchema, OpenAI json_schema). Это убирает ошибки разбора и задаёт перечисления
критериев и уровней серьёзности прямо на уровне декодирования.
"""
from __future__ import annotations

from .criteria import INDIVIDUAL_CODES, NFR_KEYS, SET_CODES

_STR = {"type": "string"}
_LINES = {"type": "array", "items": {"type": "integer"}, "description": "[первая, последняя] строка"}
_SEVERITY = {"type": "string", "enum": ["critical", "major", "minor"]}
_EVIDENCE = {"type": "array", "items": {"type": "object", "properties": {"quote": _STR, "lines": _LINES},
                                        "required": ["quote", "lines"]}}
_QUESTION = {"type": ["string", "null"],
             "description": "вопрос автору требований, ответ на который устранит дефект"}
_KINDS = ["business", "functional", "nonfunctional", "ui", "process", "architecture", "data",
          "integration", "api", "acceptance", "constraint"]

EXTRACT = {
    "type": "object",
    "properties": {"requirements": {"type": "array", "items": {
        "type": "object",
        "properties": {"doc_id": {"type": ["string", "null"]}, "section": _STR, "lines": _LINES, "quote": _STR,
                       "summary": _STR, "kind": {"type": "string", "enum": _KINDS}},
        "required": ["doc_id", "lines", "quote", "summary", "kind"]}}},
    "required": ["requirements"],
}

CHECK = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "id": _STR,
            "assessment": {"type": "object",
                           "properties": {c: {"type": "string", "enum": ["ok", "issue", "na"]} for c in INDIVIDUAL_CODES},
                           "required": INDIVIDUAL_CODES},
            "issues": {"type": "array", "items": {
                "type": "object",
                "properties": {"criterion": {"type": "string", "enum": INDIVIDUAL_CODES}, "severity": _SEVERITY,
                               "title": _STR, "description": _STR, "evidence": _EVIDENCE,
                               "related": {"type": "array", "items": _STR}, "recommendation": _STR,
                               "question": _QUESTION},
                "required": ["criterion", "severity", "title", "description", "evidence", "recommendation"]}},
            "rewrite": {"type": ["string", "null"]},
            "summary": {"type": ["string", "null"], "description": "краткая формулировка требования, 3–10 слов"}},
        "required": ["id", "assessment", "issues"]}}},
    "required": ["results"],
}

SET_CHECK = {
    "type": "object",
    "properties": {
        "assessment": {"type": "array", "items": {
            "type": "object",
            "properties": {"criterion": {"type": "string", "enum": SET_CODES},
                           "status": {"type": "string", "enum": ["ok", "issue"]}, "comment": _STR},
            "required": ["criterion", "status", "comment"]}},
        "issues": {"type": "array", "items": {
            "type": "object",
            "properties": {"criterion": {"type": "string", "enum": SET_CODES}, "severity": _SEVERITY, "title": _STR,
                           "description": _STR, "evidence": _EVIDENCE, "recommendation": _STR,
                           "question": _QUESTION},
            "required": ["criterion", "severity", "title", "description", "evidence", "recommendation"]}},
        "nfr_coverage": {"type": "array", "items": {
            "type": "object",
            "properties": {"category": {"type": "string", "enum": NFR_KEYS},
                           "status": {"type": "string", "enum": ["covered", "partial", "missing", "na"]},
                           "evidence": _EVIDENCE, "comment": _STR},
            "required": ["category", "status", "comment"]}}},
    "required": ["assessment", "issues", "nfr_coverage"],
}

VERIFY = {
    "type": "object",
    "properties": {"verdicts": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": _STR, "verdict": {"type": "string", "enum": ["confirm", "reject"]},
                       "severity": _SEVERITY, "duplicate_of": {"type": ["string", "null"]}, "reason": _STR},
        "required": ["id", "verdict", "severity", "reason"]}}},
    "required": ["verdicts"],
}

SYNTHESIZE = {
    "type": "object",
    "properties": {"summary": _STR, "dev_rationale": _STR, "test_rationale": _STR,
                   "top_fixes": {"type": "array", "items": {
                       "type": "object",
                       "properties": {"action": _STR, "finding_ids": {"type": "array", "items": _STR}},
                       "required": ["action", "finding_ids"]}}},
    "required": ["summary", "dev_rationale", "test_rationale", "top_fixes"],
}

REPAIR = {
    "type": "object",
    "properties": {
        "findings": {"type": "array", "items": {
            "type": "object",
            "properties": {"id": _STR, "drop": {"type": "boolean"}, "evidence": _EVIDENCE, "reason": _STR},
            "required": ["id", "drop", "reason"]}},
        "rewrites": {"type": "array", "items": {
            "type": "object", "properties": {"id": _STR, "rewrite": _STR}, "required": ["id", "rewrite"]}}},
    "required": ["findings", "rewrites"],
}

CLARIFY = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "priority": {"type": "string", "enum": ["blocker", "test", "clarify"]},
            "topic": {"type": "string", "enum": ["business_rules", "api", "data", "nfr", "security", "process",
                                                 "ui", "document"]},
            "question": _STR, "options": {"type": "array", "items": _STR}, "default": _STR, "why": _STR,
            "finding_ids": {"type": "array", "items": _STR}, "requirement_ids": {"type": "array", "items": _STR}},
        "required": ["priority", "topic", "question", "options", "default", "why", "finding_ids",
                     "requirement_ids"]}}},
    "required": ["questions"],
}
