"""Black-box checks of a RUNNING service (real model): health, docs, real /chat inference,
defaults, temperature 0.0 determinism, seed reproducibility, boundaries and 422s.

Usage:  python scripts/smoke_test_api.py http://localhost:8000  [--out results.json]
"""
import argparse
import json
import sys
import time

import requests

p = argparse.ArgumentParser()
p.add_argument("base_url")
p.add_argument("--out")
args = p.parse_args()
B = args.base_url.rstrip("/")
S = requests.Session()
results, failures = [], []


def check(name, ok, info=None):
    results.append({"check": name, "ok": bool(ok), "info": info})
    print(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info is not None else ""))
    if not ok:
        failures.append(name)


def chat(payload, timeout=600):
    t = time.perf_counter()
    r = S.post(f"{B}/chat", json=payload, timeout=timeout)
    return r, round((time.perf_counter() - t) * 1000)


h = S.get(f"{B}/health", timeout=30)
check("GET /health 200 with exactly 4 fields", h.status_code == 200 and set(h.json()) ==
      {"status", "model", "base_model", "quantization"}, h.json())
d = S.get(f"{B}/docs", timeout=30)
check("GET /docs 200 (Swagger UI)", d.status_code == 200 and "swagger" in d.text.lower())

r, rt = chat({"question": "What do you think about Mars?"})
body = r.json()
check("POST /chat with defaults -> 200, keys answer+latency_ms", r.status_code == 200 and set(body) == {"answer", "latency_ms"},
      {"latency_ms": body.get("latency_ms"), "client_roundtrip_ms": rt, "answer": body.get("answer", "")[:160]})
check("answer is non-empty text", isinstance(body.get("answer"), str) and body["answer"].strip() != "")

q = {"question": "Why did you start SpaceX?", "max_new_tokens": 64, "temperature": 0.0}
a1, _ = chat(q)
a2, _ = chat(q)
check("temperature 0.0 is greedy (two calls identical)", a1.json()["answer"] == a2.json()["answer"],
      a1.json()["answer"][:120])
s = {"question": "What is the biggest risk to civilization?", "max_new_tokens": 48, "temperature": 1.0, "seed": 7}
b1, _ = chat(s)
b2, _ = chat(s)
check("same seed + temperature 1.0 -> same answer", b1.json()["answer"] == b2.json()["answer"], b1.json()["answer"][:120])
b3, _ = chat({**s, "seed": 8})
check("different seed changes the sample (informative)", True, b3.json()["answer"] != b1.json()["answer"])

for payload in [{"question": "Hi", "max_new_tokens": 1}, {"question": "Hi", "max_new_tokens": 512, "temperature": 0.0},
                {"question": "Hi", "temperature": 1.5, "max_new_tokens": 8}, {"question": "x" * 2000, "max_new_tokens": 8}]:
    r, _ = chat(payload)
    check(f"valid boundary {json.dumps(payload)[:60]} -> 200", r.status_code == 200)
r, _ = chat({"question": "Hi", "max_new_tokens": 1})
check("max_new_tokens=1 yields a very short answer", len(r.json()["answer"].split()) <= 2, r.json()["answer"])

for payload in [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 2001}, {"question": "x", "max_new_tokens": 0},
                {"question": "x", "max_new_tokens": 513}, {"question": "x", "temperature": 1.6},
                {"question": "x", "temperature": -0.01}, {"question": "x", "seed": "abc"}, {"question": 5}]:
    r = S.post(f"{B}/chat", json=payload, timeout=60)
    check(f"invalid {json.dumps(payload)[:50]} -> 422", r.status_code == 422, r.status_code)

lat = []
for qq in ["How do you think about risk?", "What advice would you give to young engineers?",
           "Will AI be dangerous?"]:
    r, rt = chat({"question": qq, "max_new_tokens": 128, "temperature": 0.7, "seed": 1})
    lat.append({"question": qq, "latency_ms": r.json()["latency_ms"], "client_roundtrip_ms": rt,
                "answer_words": len(r.json()["answer"].split())})
check("latency samples (max_new_tokens=128)", True, lat)

if args.out:
    json.dump({"base_url": B, "results": results, "failures": failures}, open(args.out, "w"), indent=1)
print(f"\n{len(results) - len(failures)}/{len(results)} checks passed")
sys.exit(1 if failures else 0)
