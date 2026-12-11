"""Secondary, post-hoc evaluation (added after seeing the primary results; NOT part of the pre-registered plan).

Run inside notebook.ipynb with `%run -i` after section 13 and after eval/judge_llamacpp.py.

Finding that motivated it: under the pre-registered decoding (greedy, no repetition penalty) most fine-tuned answers
fall into repetition loops. The deployed API decodes with repeat_penalty 1.1 (app/config.py). Here all three systems
answer the same held-out questions with exactly that setting and temperature 0 (deterministic), i.e. what
POST /chat returns with temperature 0.0, and are scored with the same judge, prompts and metrics.
All three systems use the same runtime (llama.cpp on the T4): base and fine-tuned as F16 GGUF (unquantized weights),
and the published Q4_K_M GGUF.
"""
from huggingface_hub import snapshot_download

RP = 1.1            # app/config.py REPEAT_PENALTY
RP_LAST_N = 64      # llama.cpp / llama-cpp-python default window

BASE_GGUF = WORK / "base.F16.gguf"
if not BASE_GGUF.exists():
    _base_dir = snapshot_download(BASE_MODEL)
    sh(f"python {LLAMA_DIR}/convert_hf_to_gguf.py {_base_dir} --outtype f16 --outfile {BASE_GGUF} 2>&1 | tail -n 2")


def start_gen_server(gguf, port):
    log = open(WORK / f"server_{port}.log", "w")
    p = subprocess.Popen([str(BIN / "llama-server"), "-m", str(gguf), "-ngl", "99", "-c", "8192", "-np", "4",
                          "--port", str(port), "-t", str(os.cpu_count()), "--seed", str(SEED)],
                         stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).json().get("status") == "ok":
                return p
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError(open(WORK / f"server_{port}.log").read()[-2000:])


def gen_rp(port, questions):
    def one(q):
        r = requests.post(f"http://127.0.0.1:{port}/completion", json={
            "prompt": chat_prompt(q), "n_predict": MAX_NEW_TOKENS, "temperature": 0.0, "top_k": 1,
            "repeat_penalty": RP, "repeat_last_n": RP_LAST_N, "seed": SEED,
            "stop": ["<|im_end|>", "<|endoftext|>"], "cache_prompt": False}, timeout=900).json()
        t = r["timings"]
        return {"answer": r["content"].strip(), "new_tokens": t["predicted_n"],
                "hit_limit": t["predicted_n"] >= MAX_NEW_TOKENS}
    with cf.ThreadPoolExecutor(4) as ex:
        return list(ex.map(one, questions))


GEN_RP = {}
t0 = time.time()
for name, gguf in [("base", BASE_GGUF), ("ft", WORK / GGUF_F16), ("q4", OUT / GGUF_Q4)]:
    srv = start_gen_server(gguf, 8083)
    GEN_RP[name] = gen_rp(8083, eval_questions)
    srv.terminate(); srv.wait()
    json.dump(GEN_RP[name], open(OUT / f"gen_{name}_rp.json", "w"), indent=1, ensure_ascii=False)
    print(f"{name}: generated in {time.time()-t0:.0f}s")
SYSTEMS_RP = {n: [g["answer"] for g in GEN_RP[n]] for n in GEN_RP}

# automatic metrics, as in section 11
emb = SentenceTransformer(EMBED_MODEL, device="cuda")
AUTO_RP, PER_ITEM_RP = {}, {}
for name, outs in SYSTEMS_RP.items():
    E = emb.encode(outs, normalize_embeddings=True, batch_size=64)
    cos = (E * E_ref).sum(1)
    rl = np.array([scorer.score(r, o)["rougeL"].fmeasure for r, o in zip(refs, outs)])
    feats = [style_feats(o) for o in outs]
    means = {k: float(np.mean([f[k] for f in feats])) for k in FEATS}
    dist = float(np.mean([abs(means[k] - ref_mean[k]) / ref_std[k] for k in FEATS]))
    rep = np.array([repetition(o) for o in outs])
    AUTO_RP[name] = {"embed_cos_to_real": round(float(cos.mean()), 4), "rougeL_f1": round(float(rl.mean()), 4),
                     "style_distance": round(dist, 3), **{k: round(v, 3) for k, v in means.items()},
                     "repetitive_answers(4gram_rep>0.3)": int((rep > 0.3).sum())}
    PER_ITEM_RP[name] = {"cos": cos.tolist(), "rep": rep.tolist()}
del emb; gc.collect(); torch.cuda.empty_cache()

# judge, as in section 12 (llama.cpp runtime)
jsrv = start_judge()
JUDGE_RP = {}
for name, outs in SYSTEMS_RP.items():
    JUDGE_RP[name] = {"quality": expected_score([quality_prompt(q, a) for q, a in zip(qs, outs)]),
                      "style": expected_score([style_prompt(q, r, a) for q, r, a in zip(qs, refs, outs)])}
    print(f"\n{name}: quality {JUDGE_RP[name]['quality'].mean():.3f} | style {JUDGE_RP[name]['style'].mean():.3f}")
PAIR_RP = {}
for (x, y) in [("ft", "base"), ("q4", "ft")]:
    for aspect in ("style", "quality"):
        avg, p1, p2 = pairwise(SYSTEMS_RP[x], SYSTEMS_RP[y], aspect)
        PAIR_RP[f"{x}_over_{y}_{aspect}"] = {"mean_prob": round(float(avg.mean()), 3),
                                              "win_rate": round(float((avg > 0.5).mean()), 3),
                                              "first_order_mean": round(float(p1.mean()), 3),
                                              "swapped_order_mean": round(float(p2.mean()), 3),
                                              "per_item": avg.tolist()}
jsrv.terminate(); jsrv.wait()

SUMMARY_RP = {n: {"judge_quality": round(float(JUDGE_RP[n]["quality"].mean()), 3),
                  "judge_style": round(float(JUDGE_RP[n]["style"].mean()), 3), **AUTO_RP[n],
                  "mean_new_tokens": round(float(np.mean([g["new_tokens"] for g in GEN_RP[n]])), 1),
                  "hit_256_token_limit": int(sum(g["hit_limit"] for g in GEN_RP[n]))} for n in SYSTEMS_RP}
_ds = JUDGE_RP["ft"]["style"] - JUDGE_RP["base"]["style"]
_dq = JUDGE_RP["ft"]["quality"] - JUDGE_RP["base"]["quality"]
_qq = JUDGE_RP["q4"]["quality"] - JUDGE_RP["ft"]["quality"]
_qs = JUDGE_RP["q4"]["style"] - JUDGE_RP["ft"]["style"]
DECISION_RP = {
    "ft_minus_base_style": {"mean": round(float(_ds.mean()), 3), "ci95": boot_ci(_ds)},
    "ft_minus_base_quality": {"mean": round(float(_dq.mean()), 3), "ci95": boot_ci(_dq)},
    "q4_minus_ft_quality": {"mean": round(float(_qq.mean()), 3), "ci95": boot_ci(_qq)},
    "q4_minus_ft_style": {"mean": round(float(_qs.mean()), 3), "ci95": boot_ci(_qs)},
}
DECISION_RP["rule_ft_improves_style"] = bool(DECISION_RP["ft_minus_base_style"]["ci95"][0] > 0
                                             and PAIR_RP["ft_over_base_style"]["mean_prob"] > 0.5
                                             and AUTO_RP["ft"]["style_distance"] < AUTO_RP["base"]["style_distance"])
DECISION_RP["rule_ft_keeps_quality"] = bool(DECISION_RP["ft_minus_base_quality"]["ci95"][0] > -0.30)
DECISION_RP["rule_q4_acceptable"] = bool(abs(_qq.mean()) <= 0.30 and abs(_qs.mean()) <= 0.30
                                         and DECISION["q4_size_reduction"] >= 0.60)
SECONDARY = {"status": "post-hoc, added after the primary results; not pre-registered",
             "decoding": {"temperature": 0, "top_k": 1, "repeat_penalty": RP, "repeat_last_n": RP_LAST_N,
                          "max_new_tokens": MAX_NEW_TOKENS, "runtime": "llama.cpp llama-server on the T4, 4 parallel slots",
                          "base_and_ft_weights": "F16 GGUF (unquantized)", "q4_weights": GGUF_Q4},
             "summary": SUMMARY_RP, "decision": DECISION_RP,
             "pairwise": {k: {kk: vv for kk, vv in v.items() if kk != "per_item"} for k, v in PAIR_RP.items()}}
json.dump(SECONDARY, open(OUT / "secondary_rp_results.json", "w"), indent=1)
json.dump([{"id": p["id"], "question": p["question"], "real_answer": p["answer"],
            **{f"{n}_answer": SYSTEMS_RP[n][i] for n in SYSTEMS_RP},
            **{f"{n}_judge_quality": round(float(JUDGE_RP[n]["quality"][i]), 3) for n in SYSTEMS_RP},
            **{f"{n}_judge_style": round(float(JUDGE_RP[n]["style"][i]), 3) for n in SYSTEMS_RP},
            **{f"{n}_rep4": round(PER_ITEM_RP[n]["rep"][i], 3) for n in SYSTEMS_RP},
            "pair_ft_over_base_style": round(PAIR_RP["ft_over_base_style"]["per_item"][i], 3)}
           for i, p in enumerate(eval_pairs)], open(OUT / "eval_per_question_rp.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(SUMMARY_RP, indent=1)); print(json.dumps(DECISION_RP, indent=1))
print(json.dumps(SECONDARY["pairwise"], indent=1))
for i in range(4):
    print("=" * 110)
    print(f"Q: {eval_questions[i][:300]}\nREAL: {refs[i][:300]}")
    for n in SYSTEMS_RP:
        print(f"{n.upper()} (q {JUDGE_RP[n]['quality'][i]:.2f}, s {JUDGE_RP[n]['style'][i]:.2f}): {SYSTEMS_RP[n][i][:400]}")
