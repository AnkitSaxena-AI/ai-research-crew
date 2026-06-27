"""Tolerant parsers — LLMs wrap JSON in prose / code fences / trailing commas."""
from __future__ import annotations

import json
import re
from typing import Any, List, Optional

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _strip_fences(text: str) -> str:
    m = _FENCE.search(text or "")
    return m.group(1).strip() if m else (text or "").strip()


def extract_json(text: str) -> Optional[Any]:
    """Best-effort: pull the first JSON object/array out of an LLM reply."""
    if not text:
        return None
    candidate = _strip_fences(text)
    for attempt in (candidate, _first_braced(candidate, "{", "}"), _first_braced(candidate, "[", "]")):
        if not attempt:
            continue
        try:
            return json.loads(attempt)
        except Exception:
            cleaned = re.sub(r",\s*([}\]])", r"\1", attempt)  # drop trailing commas
            try:
                return json.loads(cleaned)
            except Exception:
                continue
    return None


def _first_braced(text: str, open_ch: str, close_ch: str) -> Optional[str]:
    start = text.find(open_ch)
    end = text.rfind(close_ch)
    if start != -1 and end != -1 and end > start:
        return text[start:end + 1]
    return None


def parse_str_list(text: str, limit: int = 12) -> List[str]:
    """Parse a list of strings from JSON, or fall back to lines / bullets."""
    data = extract_json(text)
    items: List[str] = []
    if isinstance(data, list):
        for x in data:
            if isinstance(x, str):
                items.append(x.strip())
            elif isinstance(x, dict):
                items.append(str(x.get("question") or x.get("query") or x.get("text") or "").strip())
    if not items:  # line / bullet fallback
        for line in (text or "").splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
            if len(line) > 8 and "?" in line or (line and len(line) > 12):
                items.append(line)
    seen, out = set(), []
    for it in items:
        it = it.strip().strip('"').strip()
        if it and it.lower() not in seen:
            seen.add(it.lower())
            out.append(it)
    return out[:limit]
