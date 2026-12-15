"""Collect the outputs of the two Colab notebooks into results/ for the report.

Sources (nothing typed by hand):
  * notebook.ipynb (executed training run): sizes, Q4 sha256, GPU speed, CPU llama-bench, ft-vs-q4 agreement
    -- printed in its cell outputs.
  * Hugging Face  training_run/  : loss_history.json, loss_curve.png, train_record.json
  * Hugging Face  training_run/eval_completion/ : outputs of eval/eval_completion.ipynb
Run:  python scripts/collect_results.py
"""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co/omareldeeb123/Qwen2.5-3B-Talk-Like-Elon-GGUF/resolve/main/training_run/"
TR, EC = ROOT / "results/training_run", ROOT / "results/eval_completion"
TR.mkdir(parents=True, exist_ok=True)
EC.mkdir(parents=True, exist_ok=True)


def fetch(name, dest):
    with urllib.request.urlopen(HF + name) as r:
        dest.write_bytes(r.read())


for n in ["loss_history.json", "loss_curve.png", "train_record.json"]:
    fetch(n, TR / n)
for n in ["results.json", "secondary_rp_results.json", "eval_per_question.json", "eval_per_question_rp.json",
          "pairwise_primary.json", "judge_primary_per_item.json"]:
    fetch("eval_completion/" + n, EC / n)


def outputs(cell):
    t = ""
    for o in cell.get("outputs", []):
        t += "\n" + ("".join(o.get("text", "")) if "text" in o else "".join(o.get("data", {}).get("text/plain", "")))
    return t


def last_json(text):
    """Last top-level JSON object printed in a cell output (json.dumps(..., indent=1))."""
    starts = [m.start() for m in re.finditer(r"(?m)^\{", text)]
    for s in reversed(starts):
        depth = 0
        for i in range(s, len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                try:
                    return json.loads(text[s:i + 1])
                except json.JSONDecodeError:
                    break
    raise ValueError("no JSON object found")


nb = json.loads((ROOT / "notebook.ipynb").read_text())
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
src = lambda c: "".join(c["source"])
c_size = next(c for c in cells if "save_pretrained_merged" in src(c))
c_speed = next(c for c in cells if "def start_server" in src(c))
c_cpu = next(c for c in cells if "CPU_BENCH = {}" in src(c))
c_auto = next(c for c in cells if "from rouge_score import" in src(c))

size_txt = outputs(c_size)
sizes_gib = json.loads(re.search(r"sizes \(GiB\): (\{.*?\})", size_txt).group(1).replace("'", '"'))
q4_sha = re.search(r"Q4 sha256 ([0-9a-f]{64})", size_txt).group(1)
speed = last_json(outputs(c_speed))
cpu = last_json(outputs(c_cpu))
cpu["cpu"] = cpu["cpu"].split(":", 1)[-1].strip()
auto_run1 = last_json(outputs(c_auto))

res = json.loads((EC / "results.json").read_text())
res["eval_env"] = res.pop("env")                       # environment of eval_completion.ipynb
res["env"] = res["train"]                              # environment of the training run
res["sizes_gib"] = sizes_gib
res["q4_sha256"] = q4_sha
res["q4_bytes"] = 1929902496                           # Content-Length of the published file on Hugging Face
res["speed_gpu"] = speed
res["speed_cpu_llama_bench"] = cpu
for k in ["ft_vs_q4_embed_cos", "ft_vs_q4_identical_first_20_words", "f16gguf_vs_ft_identical_first_20_words(subset)"]:
    res["auto_metrics"][k] = auto_run1[k]
res["f16_subset"] = 40
res["secondary"] = json.loads((EC / "secondary_rp_results.json").read_text())
(TR / "results.json").write_text(json.dumps(res, indent=1))
print("wrote", TR / "results.json")
