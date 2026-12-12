"""Measure the RUNNING service from outside (public Codespaces URL): two example requests and a latency table
on held-out questions. Writes results/codespaces/codespaces_results.json (merged with any fields already there).

Usage: python scripts/codespaces_measure.py https://<codespace>-8000.app.github.dev
"""
import json
import statistics
import sys
import time
from pathlib import Path

import requests

B = sys.argv[1].rstrip("/")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "codespaces" / "codespaces_results.json"
data = json.loads(OUT.read_text()) if OUT.exists() else {}

# 5 held-out questions from different interviews, short enough to be typical
seen, QS = set(), []
for p in json.load(open(ROOT / "data" / "elon_qa.json")):
    if p["split"] == "eval" and p["interview_id"] not in seen and 30 < len(p["question"]) < 200:
        seen.add(p["interview_id"]); QS.append(p["question"])
QS = QS[:5]


def post(payload):
    t = time.perf_counter()
    r = requests.post(f"{B}/chat", json=payload, timeout=900)
    r.raise_for_status()
    return r.json(), round((time.perf_counter() - t) * 1000)


data["public_url"] = B
data["health"] = requests.get(f"{B}/health", timeout=30).json()
examples = []
for req in [{"question": "Why do you think humanity needs to become multiplanetary?", "max_new_tokens": 128, "temperature": 0.0},
            {"question": "What advice would you give to a young engineer starting a company?", "max_new_tokens": 128,
             "temperature": 0.7, "seed": 42}]:
    resp, _ = post(req)
    examples.append({"request": req, "response": resp})
    print(json.dumps(examples[-1], ensure_ascii=False)[:400])
data["examples"] = examples

table = []
for setting in [{"max_new_tokens": 64, "temperature": 0.0}, {"max_new_tokens": 128, "temperature": 0.0},
                {"max_new_tokens": 256, "temperature": 0.0}, {"max_new_tokens": 256, "temperature": 0.7, "seed": 1}]:
    lat, cli, words = [], [], []
    for q in QS:
        resp, rt = post({"question": q, **setting})
        lat.append(resp["latency_ms"]); cli.append(rt); words.append(len(resp["answer"].split()))
    row = {"setting": ", ".join(f"{k}={v}" for k, v in setting.items()), "n": len(QS),
           "median_ms": int(statistics.median(lat)), "min_ms": min(lat), "max_ms": max(lat),
           "mean_words": round(statistics.mean(words), 1), "client_median_ms": int(statistics.median(cli))}
    table.append(row)
    print(row)
data["latency_table"] = table
data["latency_questions"] = QS
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
print("wrote", OUT)
