"""Clients for the Lehmus AI judge / embedding models (OpenAI-compatible)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

BASE = os.environ["LEHMUS_API_BASE"].rstrip("/")
KEY = os.environ["LEHMUS_API_KEY"]
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "azsydsttjnlbfjbgqnwd")  # GPT OSS 120B
FAST_MODEL = os.environ.get("FAST_MODEL", "wnofibsjlomanbprgbdp")    # Gemma4 26B MoE
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sxnzyzvwqxurdogkfxoe")

client = OpenAI(base_url=BASE, api_key=KEY, timeout=180, max_retries=3)
