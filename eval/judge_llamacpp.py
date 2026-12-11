"""Section 12, re-run on llama.cpp.

Run inside notebook.ipynb with `%run -i` (it uses the notebook's variables: SYSTEMS, qs, refs, jtok, DIGITS, AB,
quality_prompt, style_prompt, pair_prompt, expected_score, BIN, WORK, OUT, ...).

Why: the judge in section 12 (Llama-3.1-8B-Instruct, bitsandbytes 4-bit, transformers) needed ~20 s per batch of
4 prompts on the free T4, i.e. about 3.5 hours for the whole plan. We keep the same judge model, the same prompts and
the same scoring (expected value of the judge's next-token distribution renormalised over the answer tokens), and only
change the runtime: the Q4_K_M GGUF of the same Llama-3.1-8B-Instruct model served by llama.cpp on the same T4.
All systems are re-scored with this judge so that every number comes from one judge. The scores the bitsandbytes
judge finished before the switch (base and fine-tuned) are saved to judge_bnb_partial.json and correlated below.
"""
import concurrent.futures as cf
import math

from huggingface_hub import hf_hub_download

# ---- free the GPU from the transformers judge, keep its partial scores --------------------------------------------
try:
    del judge
except NameError:
    pass
gc.collect(); torch.cuda.empty_cache()
JUDGE_BNB_PARTIAL = {k: {kk: [round(float(x), 4) for x in vv] for kk, vv in v.items()} for k, v in JUDGE.items()}
json.dump(JUDGE_BNB_PARTIAL, open(OUT / "judge_bnb_partial.json", "w"))
print("bitsandbytes judge, systems finished before the switch:",
      {k: {kk: round(float(np.mean(vv)), 3) for kk, vv in v.items()} for k, v in JUDGE_BNB_PARTIAL.items()})

# ---- judge model as GGUF ----------------------------------------------------------------------------------------
JUDGE_GGUF_FILE = "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
JUDGE_GGUF, JUDGE_GGUF_REPO = None, None
for _repo in ["bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "unsloth/Meta-Llama-3.1-8B-Instruct-GGUF"]:
    try:
        JUDGE_GGUF = hf_hub_download(_repo, JUDGE_GGUF_FILE, local_dir=str(WORK / "judge"))
        JUDGE_GGUF_REPO = _repo
        break
    except Exception as e:
        print(_repo, "->", type(e).__name__, str(e)[:200])
assert JUDGE_GGUF, "judge GGUF not found"
print("judge:", JUDGE_GGUF_REPO, JUDGE_GGUF_FILE)

JPORT = 8090


def start_judge():
    log = open(WORK / "judge_server.log", "w")
    p = subprocess.Popen([str(BIN / "llama-server"), "-m", JUDGE_GGUF, "-ngl", "99", "-c", "16384", "-np", "4",
                          "--port", str(JPORT), "-t", str(os.cpu_count())], stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        try:
            if requests.get(f"http://127.0.0.1:{JPORT}/health", timeout=2).json().get("status") == "ok":
                return p
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError(open(WORK / "judge_server.log").read()[-2000:])


_ID2STR = {}


def _probs_one(text, ids):
    toks = jtok(text, add_special_tokens=False)["input_ids"]  # exactly the tokens the transformers judge saw
    r = requests.post(f"http://127.0.0.1:{JPORT}/completion",
                      json={"prompt": toks, "n_predict": 1, "n_probs": 50, "temperature": 0.0,
                            "cache_prompt": False}, timeout=900).json()
    cp = r["completion_probabilities"][0]
    found = {}
    if "top_logprobs" in cp:      # current llama.cpp server format
        for t in cp["top_logprobs"]:
            found[t["id"]] = math.exp(t["logprob"])
    else:                          # older format
        for t in cp.get("probs", []):
            tid = t.get("id")
            if tid is None:
                tid = jtok.convert_tokens_to_ids(t["tok_str"])
            found[tid] = t["prob"]
    p = np.array([found.get(i, 0.0) for i in ids], dtype=float)
    return p / p.sum() if p.sum() > 0 else np.full(len(ids), 1.0 / len(ids))


def next_token_probs(prompts, ids, bs=4):
    """Same contract as section 12: P(answer token) renormalised over `ids`, one row per prompt."""
    texts = [jtok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in prompts]
    out = [None] * len(texts)
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(_probs_one, t, ids): i for i, t in enumerate(texts)}
        for n, f in enumerate(cf.as_completed(futs), 1):
            out[futs[f]] = f.result()
            if n % 20 == 0 or n == len(texts):
                print(f"  {n}/{len(texts)}", end="\r")
    return np.array(out)


def pairwise(x, y, aspect):
    """P(x preferred over y), averaged over both presentation orders (as in section 12)."""
    p1 = next_token_probs([pair_prompt(q, a, b, aspect) for q, a, b in zip(qs, x, y)], AB)[:, 0]
    p2 = next_token_probs([pair_prompt(q, b, a, aspect) for q, a, b in zip(qs, x, y)], AB)[:, 1]
    return (p1 + p2) / 2, p1, p2


jsrv = start_judge()
# sanity check: one raw response
_t = jtok.apply_chat_template([{"role": "user", "content": quality_prompt(qs[0], refs[0])}], tokenize=False,
                              add_generation_prompt=True)
print("check, P(1..5) for the first real answer:", np.round(_probs_one(_t, DIGITS), 3))

JUDGE = {}
t0 = time.time()
for name, outs in SYSTEMS.items():
    JUDGE[name] = {"quality": expected_score([quality_prompt(q, a) for q, a in zip(qs, outs)]),
                   "style": expected_score([style_prompt(q, r, a) for q, r, a in zip(qs, refs, outs)])}
    print(f"\n{name}: quality {JUDGE[name]['quality'].mean():.3f} | style {JUDGE[name]['style'].mean():.3f}"
          f"  ({time.time()-t0:.0f}s)")
JUDGE["real_elon"] = {"quality": expected_score([quality_prompt(q, r) for q, r in zip(qs, refs)])}
print(f"\nreal Elon answers: quality {JUDGE['real_elon']['quality'].mean():.3f}")

PAIR = {}
for (x, y) in [("ft", "base"), ("q4", "ft")]:
    for aspect in ("style", "quality"):
        avg, p1, p2 = pairwise(SYSTEMS[x], SYSTEMS[y], aspect)
        PAIR[f"{x}_over_{y}_{aspect}"] = {"mean_prob": round(float(avg.mean()), 3),
                                           "win_rate": round(float((avg > 0.5).mean()), 3),
                                           "first_order_mean": round(float(p1.mean()), 3),
                                           "swapped_order_mean": round(float(p2.mean()), 3), "per_item": avg.tolist()}
JUDGE_SECONDS = time.time() - t0
print(f"\njudge time {JUDGE_SECONDS:.0f}s")
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_item"} for k, v in PAIR.items()}, indent=1))

# agreement between the two runtimes of the same judge on the items both scored
JUDGE_AGREEMENT = {}
for k, v in JUDGE_BNB_PARTIAL.items():
    for kk, vv in v.items():
        if len(vv) == len(qs):
            a, b = np.array(vv), JUDGE[k][kk]
            JUDGE_AGREEMENT[f"{k}_{kk}"] = {"pearson_r": round(float(np.corrcoef(a, b)[0, 1]), 3),
                                            "mean_bnb": round(float(a.mean()), 3), "mean_gguf": round(float(b.mean()), 3)}
print("bitsandbytes vs GGUF judge:", json.dumps(JUDGE_AGREEMENT, indent=1))
json.dump({"judge_model": "Llama-3.1-8B-Instruct", "runtime": "llama.cpp llama-server, CUDA (T4)",
           "gguf_repo": JUDGE_GGUF_REPO, "gguf_file": JUDGE_GGUF_FILE, "judge_seconds": round(JUDGE_SECONDS),
           "reason": "transformers + bitsandbytes judge took ~20 s per batch of 4 on the T4 (~3.5 h in total)",
           "agreement_with_bnb_judge": JUDGE_AGREEMENT}, open(OUT / "judge_info.json", "w"), indent=1)
jsrv.terminate(); jsrv.wait()
