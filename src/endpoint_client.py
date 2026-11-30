"""Cached, rate-limited client for the LiteratureExplorer endpoint.

- Every real HTTP request is appended to data/raw/requests_log.jsonl
  (this file doubles as the request counter for the ~1000 budget).
- Results are cached per (route, payload) in data/raw/<route>/<hash>.json,
  so re-running a script never re-sends a request it already has.
- At most 2 requests run in parallel; 429/502/503 are retried with back-off.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

BASE = os.environ["LE_API_BASE"].rstrip("/")
KEY = os.environ["LE_API_KEY"]
MAX_REQUESTS = int(os.environ.get("LE_MAX_REQUESTS", "900"))

RAW_DIR = ROOT / "data" / "raw"
LOG_FILE = RAW_DIR / "requests_log.jsonl"
RAW_DIR.mkdir(parents=True, exist_ok=True)

_write_lock = threading.Lock()
_parallel = threading.Semaphore(2)
RETRY_STATUS = {429, 502, 503, 504}


def requests_used() -> int:
    if not LOG_FILE.exists():
        return 0
    with LOG_FILE.open() as f:
        return sum(1 for _ in f)


def _cache_path(route: str, payload, extra: str = "") -> Path:
    blob = json.dumps({"route": route, "payload": payload, "extra": extra}, sort_keys=True)
    h = hashlib.sha256(blob.encode()).hexdigest()[:16]
    return RAW_DIR / route.strip("/").replace("/", "_") / f"{h}.json"


def call(route: str, payload=None, *, raw_body: str | None = None, headers: dict | None = None,
         auth: bool = True, tag: str = "", cache_key: str = "", use_cache: bool = True,
         retry: bool = True, timeout: float = 120.0, method: str = "POST") -> dict:
    """POST to the endpoint and return a record with status, latency and response.

    raw_body / headers / auth let system tests send malformed or unauthenticated
    requests. cache_key distinguishes intentional repeats (e.g. consistency runs).
    """
    path = _cache_path(route, payload if raw_body is None else raw_body,
                       extra=f"{cache_key}|auth={auth}|{json.dumps(headers, sort_keys=True)}"
                       + ("" if method == "POST" else f"|{method}"))
    if use_cache and path.exists():
        return json.loads(path.read_text())

    hdrs = {"Content-Type": "application/json"}
    if auth:
        hdrs["Authorization"] = f"Bearer {KEY}"
    if headers:
        hdrs.update(headers)
    body = raw_body if raw_body is not None else json.dumps(payload)

    attempts, record = 0, None
    with _parallel:
        while True:
            if requests_used() >= MAX_REQUESTS:
                raise RuntimeError(f"Request budget reached ({MAX_REQUESTS}). Raise LE_MAX_REQUESTS deliberately if needed.")
            attempts += 1
            t0 = time.perf_counter()
            err = None
            try:
                r = requests.request(method, BASE + route, data=body.encode() if method != "GET" else None,
                                     headers=hdrs, timeout=timeout)
                status, text = r.status_code, r.text
            except requests.RequestException as e:
                status, text, err = None, "", repr(e)
            latency = time.perf_counter() - t0
            try:
                parsed = json.loads(text) if text else None
            except json.JSONDecodeError:
                parsed = None
            record = {
                "tag": tag, "method": method, "route": route, "payload": payload, "raw_body": raw_body,
                "auth": auth, "status": status, "latency_s": round(latency, 3),
                "response": parsed, "response_text": None if parsed is not None else text[:5000],
                "error": err, "attempt": attempts,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            with _write_lock, LOG_FILE.open("a") as f:
                f.write(json.dumps(record) + "\n")
            if retry and (status in RETRY_STATUS or status is None) and attempts < 4:
                time.sleep(5 * 2 ** (attempts - 1))  # 5s, 10s, 20s
                continue
            break

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
    return record


def get_context(query: str, **kw) -> dict:
    return call("/v1/context", {"query": query}, **kw)


def chat(question: str, **kw) -> dict:
    return call("/v1/chat/completions", {"messages": [{"role": "user", "content": question}]}, **kw)
