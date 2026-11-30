"""Send 2 requests (one per route) to inspect the response formats."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.endpoint_client import chat, get_context, requests_used  # noqa: E402

Q = "What is WOLF?"


def show(name, rec):
    print(f"\n===== {name}: HTTP {rec['status']}  {rec['latency_s']}s =====")
    print(json.dumps(rec["response"] if rec["response"] is not None else rec["response_text"],
                     indent=2)[:3000])


if __name__ == "__main__":
    show("/v1/context", get_context(Q, tag="probe"))
    show("/v1/chat/completions", chat(Q, tag="probe"))
    print(f"\nEndpoint requests used so far: {requests_used()}")
