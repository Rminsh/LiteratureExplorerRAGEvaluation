"""Check that the Lehmus judge and embedding models are reachable (university network/VPN)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.lehmus import EMBED_MODEL, FAST_MODEL, JUDGE_MODEL, client  # noqa: E402

ok = True
for name, model in [("Gemma4 26B (fast)", FAST_MODEL), ("GPT OSS 120B (judge)", JUDGE_MODEL)]:
    t0 = time.perf_counter()
    try:
        r = client.chat.completions.create(
            model=model, max_tokens=200,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}])
        print(f"[ok]   {name}: {r.choices[0].message.content!r}  ({time.perf_counter()-t0:.1f}s)")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")

t0 = time.perf_counter()
try:
    e = client.embeddings.create(model=EMBED_MODEL, input=["Bananas are yellow."])
    print(f"[ok]   embeddings: dim={len(e.data[0].embedding)}  ({time.perf_counter()-t0:.1f}s)")
except Exception as e:  # noqa: BLE001
    ok = False
    print(f"[FAIL] embeddings: {type(e).__name__}: {e}")

sys.exit(0 if ok else 1)
