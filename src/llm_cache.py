"""Disk-cached chat calls to the Lehmus models, with robust JSON parsing.

Every prompt/response pair is stored in data/cache/llm/<namespace>/<hash>.json,
so re-running a script never re-sends a prompt it has already answered.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .lehmus import client

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache" / "llm"


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:20]


def parse_json(text: str | None):
    if not text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def chat(model: str, messages: list[dict], *, ns: str, temperature: float = 0.0,
         max_tokens: int = 4000, salt: str = "") -> str:
    path = CACHE / ns / f"{_key(model, messages, temperature, max_tokens, salt)}.json"
    if path.exists():
        return json.loads(path.read_text())["content"]
    r = client.chat.completions.create(model=model, messages=messages,
                                       temperature=temperature, max_tokens=max_tokens)
    content = r.choices[0].message.content or ""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": model, "messages": messages, "content": content}, indent=1))
    return content


def chat_json(model: str, messages: list[dict], *, ns: str, tries: int = 2, **kw):
    """Return (parsed_json_or_None, raw_text). Retries with a salt if JSON is unparsable."""
    raw = ""
    for i in range(tries):
        raw = chat(model, messages, ns=ns, salt=f"try{i}" if i else "", **kw)
        parsed = parse_json(raw)
        if parsed is not None:
            return parsed, raw
    return None, raw
