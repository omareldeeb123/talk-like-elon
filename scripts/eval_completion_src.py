# %% [markdown]
# # Talk Like Elon — completing the evaluation
#
# **AI Platforms course project, Alexandria University (Fall 2026).**
#
# `notebook.ipynb` (the training notebook) ran on a free Colab T4: dataset → base answers → LoRA training →
# fine-tuned answers → merge → GGUF F16 → Q4_K_M → quantized answers → automatic metrics → LLM-judge scores for
# every system. Then Colab's free GPU quota ran out while the judge's **pairwise** comparisons were still
# running, and the GPU session ended. Training, quantization and all answers had already been uploaded to
# our Hugging Face repository (`training_run/`), so **nothing is trained again here**.
#
# This notebook downloads those saved artifacts and finishes the evaluation on a new free T4 session:
#
# 1. **Primary evaluation (pre-registered, `eval/EVAL_PLAN.md`)**: the same answers from the training run
#    (greedy, no repetition penalty), the same judge model, prompts and scoring. The per-system judge scores are
#    recomputed (they were only kept in memory) and must reproduce the means printed by `notebook.ipynb`.
#    Then the pairwise comparisons, bootstrap intervals and decision rules, the side-by-side answers and the
#    failure cases.
# 2. **Secondary evaluation (post-hoc, not pre-registered)**: the training run showed that most greedy
#    fine-tuned answers fall into repetition loops. The deployed API decodes with `repeat_penalty 1.1`
#    (`app/config.py`). Base, fine-tuned (unquantized F16) and Q4_K_M answer the same held-out questions with
#    exactly that setting at temperature 0, and are scored the same way.
#
# Runtime: llama.cpp for every model, the judge included (`eval/judge_llamacpp.py` explains why the judge
# runs on llama.cpp instead of transformers + bitsandbytes).

# %%
import os, sys, json, time, platform, subprocess, re, gc, shutil, hashlib, pathlib, datetime, math, glob
import concurrent.futures as cf
RUN_START = time.time()
SEED = 3407
BASE_MODEL = "unsloth/Qwen2.5-3B-Instruct"
JUDGE_TOKENIZER = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"   # tokenizer of the judge in notebook.ipynb
JUDGE_GGUF_REPOS = ["bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "unsloth/Meta-Llama-3.1-8B-Instruct-GGUF"]
JUDGE_GGUF_FILE = "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
HF_REPO_ID = "omareldeeb123/Qwen2.5-3B-Talk-Like-Elon-GGUF"
MODEL_NAME = "qwen2.5-3b-talk-like-elon"
GGUF_Q4 = f"{MODEL_NAME}.Q4_K_M.gguf"
Q4_SHA256_TRAINING_RUN = "c6acdf96b7a7cfa2c53812c8beac21b13976071db0a13533d901eff5a7e202c6"
SYSTEM_PROMPT = (
    "You are an AI imitation of Elon Musk's speaking style, trained on public interview transcripts. "
    "Answer the interviewer's question in the first person, the way Elon Musk talks in interviews: "
    "direct, conversational, thinking from first principles about engineering, technology and the "
    "long-term future. Your answers are AI-generated and are not real quotes."
)
MAX_NEW_TOKENS = 256
RP, RP_LAST_N = 1.1, 64           # app/config.py REPEAT_PENALTY; llama.cpp default window
LLAMA_RELEASE = "b13171"           # prebuilt CUDA build (closest release to the training run's commit)
LLAMA_COMMIT = "3118aeab4c604f6a9bb958e0230b377101ae1357"   # commit used in notebook.ipynb (GGUF converter)

# values printed by notebook.ipynb (training run), used for the size rule and for the reproducibility check
TRAINING_RUN = {
    "sizes_bytes_note": "printed by notebook.ipynb section 9",
    "sizes_gib": {"lora_adapter_dir": 0.122, "merged_16bit_safetensors": 5.748, "gguf_f16": 5.754, "gguf_q4_k_m": 1.797},
    "judge_means": {"base": {"quality": 3.989, "style": 3.075}, "ft": {"quality": 2.138, "style": 1.773},
                    "q4": {"quality": 2.110, "style": 1.789}, "real_elon": {"quality": 3.560}},
}

OUT = pathlib.Path("/content/eval_outputs"); WORK = pathlib.Path("/tmp/work")
OUT.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
print("start (UTC):", datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))

def sh(cmd, check=True, tail=3000):
    print("$", cmd)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    out = (r.stdout + r.stderr).strip()
    if out:
        print(out[-tail:])
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}")
    return r

# Hugging Face token from the Colab secret HF_TOKEN (never written into the notebook). Checked first, so a
# missing secret stops the run immediately instead of after an hour.
from google.colab import userdata
HF_TOKEN = userdata.get("HF_TOKEN")
from huggingface_hub import HfApi
api = HfApi(token=HF_TOKEN)
print("Hugging Face user:", api.whoami()["name"])

# This notebook needs a GPU runtime (Runtime -> Change runtime type -> T4 GPU). Stop now with a clear message
# instead of failing later inside the llama.cpp setup.
_smi = subprocess.run("nvidia-smi -L", shell=True, text=True, capture_output=True)
print(_smi.stdout.strip() or _smi.stderr.strip())
if _smi.returncode != 0 or "GPU" not in _smi.stdout:
    raise SystemExit("NO GPU in this Colab session. Runtime -> Change runtime type -> T4 GPU -> Save, then "
                     "Runtime -> Run all again. If Colab says it cannot connect to a GPU, this account's free "
                     "GPU quota is used up: try again later or with another account.")

# %% [markdown]
# ## 1. Packages, llama.cpp and environment record
# llama.cpp: the official prebuilt Linux CUDA binaries (compiling took ~1 h 50 min on the 2-CPU Colab machine in
# the training run). If they cannot run here, it falls back to compiling `llama-server` from source.

# %%
sh("pip install -q rouge_score sentence-transformers peft 2>&1 | tail -n 2", check=False)
LLAMA_SRC = pathlib.Path("/tmp/llama.cpp")          # source at the training run's commit, for the GGUF converter
if not LLAMA_SRC.exists():
    sh(f"git init -q {LLAMA_SRC} && cd {LLAMA_SRC} && git remote add origin https://github.com/ggml-org/llama.cpp "
       f"&& git fetch -q --depth 1 origin {LLAMA_COMMIT} && git checkout -q FETCH_HEAD")
sh(f"pip install -q {LLAMA_SRC}/gguf-py 2>&1 | tail -n 2", check=False)

os.environ["CUDA_CACHE_MAXSIZE"] = str(4 * 1024**3)   # keep JIT-compiled CUDA kernels between server starts
REL = pathlib.Path("/tmp/llama-release")
LLAMA_BUILD = None
try:
    REL.mkdir(exist_ok=True)
    base_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE}"
    for f in [f"llama-{LLAMA_RELEASE}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{LLAMA_RELEASE}-bin-ubuntu-cuda-12.8-x64.tar.gz"]:
        sh(f"cd {REL} && wget -q {base_url}/{f} && tar -xzf {f} && rm {f}")
    BIN = pathlib.Path(glob.glob(f"{REL}/**/llama-server", recursive=True)[0]).parent
    for lib in glob.glob(f"{REL}/cudart-*/**/*.so*", recursive=True):
        shutil.copy(lib, BIN)                         # binaries look for the CUDA runtime next to themselves
    r = sh(f"{BIN}/llama-server --list-devices", check=False)
    assert r.returncode == 0 and "CUDA0" in r.stdout + r.stderr, "prebuilt llama-server cannot use the GPU here"
    LLAMA_BUILD = f"official release {LLAMA_RELEASE}, ubuntu-cuda-12.8-x64"
except Exception as e:
    print("prebuilt binaries not usable:", e, "-> building llama-server from source (slow)")
    for _so in glob.glob(f"{REL}/**/libggml-cuda.so", recursive=True):   # diagnostics: missing shared libraries
        sh(f"ldd {_so} | grep -i 'not found' || echo 'ldd: no missing libraries'", check=False)
    _nvcc = shutil.which("nvcc") or next((c for c in sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True)), None)
    assert _nvcc, "no CUDA compiler (nvcc) on this machine: is this a GPU runtime?"
    os.environ["PATH"] = str(pathlib.Path(_nvcc).parent) + ":" + os.environ["PATH"]
    os.environ["CUDACXX"] = _nvcc
    sh(f"cd {LLAMA_SRC} && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER={_nvcc} -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF "
       f"-DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build build -j 4 --target llama-server 2>&1 | tail -n 3")
    BIN = LLAMA_SRC / "build" / "bin"
    LLAMA_BUILD = f"built from source at commit {LLAMA_COMMIT}"

import torch, transformers, peft, numpy as np, requests
from importlib.metadata import version as _v
ENV = {"gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "cpu_count": os.cpu_count(),
       "python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
       "peft": peft.__version__, "sentence_transformers": _v("sentence-transformers"),
       "llama_cpp": LLAMA_BUILD, "gguf_converter_commit": LLAMA_COMMIT, "seed": SEED}
sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; grep PRETTY_NAME /etc/os-release", check=False)
print(json.dumps(ENV, indent=1))

# %% [markdown]
# ## 2. Saved artifacts from the training run (Hugging Face `training_run/`) and the dataset

# %%
from huggingface_hub import hf_hub_download, snapshot_download
RUN_DIR = pathlib.Path(snapshot_download(HF_REPO_ID, allow_patterns=["training_run/*"], local_dir=str(WORK / "hf"),
                                         token=HF_TOKEN)) / "training_run"
print(sorted(p.name for p in RUN_DIR.iterdir()))
Q4_PATH = pathlib.Path(hf_hub_download(HF_REPO_ID, GGUF_Q4, local_dir=str(WORK / "hf"), token=HF_TOKEN))

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
assert sha256(Q4_PATH) == Q4_SHA256_TRAINING_RUN
print("Q4_K_M GGUF from Hugging Face matches the training run's sha256:", Q4_SHA256_TRAINING_RUN)

DATA_URL = "https://raw.githubusercontent.com/omareldeeb123/talk-like-elon/main/data/elon_qa.json"
DATA_PATH = WORK / "elon_qa.json"
import urllib.request; urllib.request.urlretrieve(DATA_URL, DATA_PATH)
print("dataset sha256:", sha256(DATA_PATH))
pairs = json.load(open(DATA_PATH))
eval_pairs = [p for p in pairs if p["split"] == "eval"]
eval_questions = [p["question"] for p in eval_pairs]
qs, refs = eval_questions, [p["answer"] for p in eval_pairs]

GEN = {n: json.load(open(RUN_DIR / f"gen_{n}.json")) for n in ("base", "ft", "q4")}
f16_gen = json.load(open(RUN_DIR / "gen_f16gguf.json"))
TRAIN_RECORD = json.load(open(RUN_DIR / "train_record.json"))
assert all(len(g) == len(eval_pairs) == 176 for g in GEN.values())
SYSTEMS = {n: [g["answer"] for g in GEN[n]] for n in GEN}
print(f"eval questions {len(eval_pairs)} | training run: {TRAIN_RECORD['steps']} steps, "
      f"{TRAIN_RECORD['train_minutes']} min on {TRAIN_RECORD['gpu']}")

from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
def chat_prompt(question):
    """Prompt string — identical to notebook.ipynb and the FastAPI service."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

# %% [markdown]
# ## 3. llama.cpp server helpers (judge and generation)

# %%
def start_server(gguf, port, ctx, n_parallel, name):
    log_path = WORK / f"server_{name}.log"
    p = subprocess.Popen([str(BIN / "llama-server"), "-m", str(gguf), "-ngl", "99", "-c", str(ctx), "-np", str(n_parallel),
                          "--port", str(port), "-t", str(os.cpu_count()), "--seed", str(SEED)],
                         stdout=open(log_path, "w"), stderr=subprocess.STDOUT)
    for _ in range(1800):                      # first start may JIT-compile CUDA kernels
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).json().get("status") == "ok":
                log = open(log_path).read()
                offl = re.findall(r"offloaded \d+/\d+ layers to GPU", log)
                print(f"{name} server ready on :{port} ({offl[-1] if offl else 'offload info not found'})")
                return p
        except Exception:
            pass
        if p.poll() is not None:
            break
        time.sleep(1)
    raise RuntimeError(open(log_path).read()[-3000:])

def stop_server(p):
    p.terminate()
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
    gc.collect()

# %% [markdown]
# ## 4. Automatic metrics (same code as `notebook.ipynb` section 11)

# %%
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
emb = SentenceTransformer(EMBED_MODEL, device="cuda")
E_ref = emb.encode(refs, normalize_embeddings=True, batch_size=64)
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
ASSISTANT_RE = re.compile(r"\b(as an ai|ai language model|i'm an ai|language model|great question|i'd be happy|"
                          r"here are|in summary|in conclusion|it's important to note|certainly!|absolutely!|"
                          r"i hope this helps|let me know|feel free)\b", re.I)
MARKER_RE = re.compile(r"\b(i mean|you know|basically|sort of|kind of|i think|i guess|obviously|"
                       r"fundamentally|actually|like,|well,|yeah|pretty much|really)\b", re.I)
FIRST_RE = re.compile(r"\b(i|i'm|i've|i'd|i'll|me|my|mine)\b", re.I)
MD_RE = re.compile(r"(^\s*([-*•]|\d+[.)])\s+|\*\*|^#+\s)", re.M)

def style_feats(t):
    w = max(1, len(t.split()))
    return {"words": w, "markdown": 1.0 if MD_RE.search(t) else 0.0,
            "assistant_phrases_per_100w": 100 * len(ASSISTANT_RE.findall(t)) / w,
            "first_person_per_100w": 100 * len(FIRST_RE.findall(t)) / w,
            "spoken_markers_per_100w": 100 * len(MARKER_RE.findall(t)) / w}

def repetition(t):
    toks = t.lower().split()
    grams = [" ".join(toks[i:i+4]) for i in range(len(toks) - 3)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0

ref_feats = [style_feats(t) for t in refs]
FEATS = list(ref_feats[0])
ref_mean = {k: float(np.mean([f[k] for f in ref_feats])) for k in FEATS}
ref_std = {k: float(np.std([f[k] for f in ref_feats])) or 1.0 for k in FEATS}

def auto_metrics(systems):
    auto, per_item = {}, {}
    for name, outs in systems.items():
        E = emb.encode(outs, normalize_embeddings=True, batch_size=64)
        cos = (E * E_ref).sum(1)
        rl = np.array([scorer.score(r, o)["rougeL"].fmeasure for r, o in zip(refs, outs)])
        feats = [style_feats(o) for o in outs]
        means = {k: float(np.mean([f[k] for f in feats])) for k in FEATS}
        dist = float(np.mean([abs(means[k] - ref_mean[k]) / ref_std[k] for k in FEATS]))
        rep = np.array([repetition(o) for o in outs])
        auto[name] = {"embed_cos_to_real": round(float(cos.mean()), 4), "rougeL_f1": round(float(rl.mean()), 4),
                      "style_distance": round(dist, 3), **{k: round(v, 3) for k, v in means.items()},
                      "repetitive_answers(4gram_rep>0.3)": int((rep > 0.3).sum())}
        per_item[name] = {"cos": cos.tolist(), "rougeL": rl.tolist(), "rep": rep.tolist()}
    auto["real_elon"] = {k: round(v, 3) for k, v in ref_mean.items()}
    return auto, per_item

AUTO, PER_ITEM = auto_metrics(SYSTEMS)
print(json.dumps(AUTO, indent=1))

# %% [markdown]
# ## 5. LLM judge: Llama-3.1-8B-Instruct (Q4_K_M GGUF) on llama.cpp
# Same prompts and scoring as `notebook.ipynb` section 12: the expected value of the judge's next-token
# distribution over the answer tokens ("1".."5" or "A"/"B"), from the judge's own tokenizer and chat template.
# Pairwise comparisons are asked in both presentation orders and averaged.

# %%
jtok = AutoTokenizer.from_pretrained(JUDGE_TOKENIZER)
DIGITS = [jtok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 6)]
AB = [jtok.encode(x, add_special_tokens=False)[0] for x in ("A", "B")]
JUDGE_GGUF, JUDGE_GGUF_REPO = None, None
for _repo in JUDGE_GGUF_REPOS:
    try:
        JUDGE_GGUF = hf_hub_download(_repo, JUDGE_GGUF_FILE, local_dir=str(WORK / "judge"))
        JUDGE_GGUF_REPO = _repo
        break
    except Exception as e:
        print(_repo, "->", type(e).__name__, str(e)[:200])
assert JUDGE_GGUF
print("judge:", JUDGE_GGUF_REPO, JUDGE_GGUF_FILE)

def clip(t, n=1800):
    return t if len(t) <= n else t[:n] + " …"

def quality_prompt(q, a):
    return ("You are grading an answer given in a live interview.\n\n"
            f"QUESTION:\n{clip(q)}\n\nANSWER:\n{clip(a)}\n\n"
            "Rate the QUALITY of the answer from 1 (very poor) to 5 (excellent): is it relevant to the question, "
            "coherent, specific and informative, and free of repetition, rambling or obvious errors? "
            "Ignore whose voice or style it is written in. Reply with a single digit 1-5.")

def style_prompt(q, ref, a):
    return ("Below is a real answer Elon Musk gave in an interview, shown as a reference for how he speaks, "
            "followed by a CANDIDATE answer to the same question.\n\n"
            f"QUESTION:\n{clip(q)}\n\nREAL ELON MUSK ANSWER (style reference):\n{clip(ref)}\n\n"
            f"CANDIDATE ANSWER:\n{clip(a)}\n\n"
            "Rate from 1 to 5 how much the CANDIDATE sounds like Elon Musk speaking in a live interview "
            "(spoken, first person, conversational, his typical phrasing and attitude) rather than a written "
            "AI-assistant answer. Judge the speaking style only, not whether the facts match the reference. "
            "Reply with a single digit 1-5.")

def pair_prompt(q, a, b, aspect):
    crit = ("sounds more like Elon Musk himself speaking in a live interview" if aspect == "style"
            else "is the better answer: more relevant, coherent, specific and informative")
    return (f"QUESTION:\n{clip(q)}\n\nANSWER A:\n{clip(a)}\n\nANSWER B:\n{clip(b)}\n\n"
            f"Which answer {crit}? Reply with a single letter, A or B.")

JPORT = 8090
JUDGE_SRV = {"p": None}
import threading
_judge_lock = threading.Lock()

def ensure_judge():
    with _judge_lock:                       # several worker threads may notice a stopped server at once
        p = JUDGE_SRV["p"]
        if p is None or p.poll() is not None:
            if p is not None:
                print("\njudge server had stopped; restarting. Log tail:\n", open(WORK / "server_judge.log").read()[-1500:])
            JUDGE_SRV["p"] = start_server(JUDGE_GGUF, JPORT, ctx=16384, n_parallel=4, name="judge")

def _probs_one(text, ids):
    toks = jtok(text, add_special_tokens=False)["input_ids"]
    for attempt in range(6):
        try:
            r = requests.post(f"http://127.0.0.1:{JPORT}/completion",
                              json={"prompt": toks, "n_predict": 1, "n_probs": 50, "temperature": 0.0,
                                    "cache_prompt": False}, timeout=900).json()
            cp = r["completion_probabilities"][0]
            break
        except Exception as e:
            if attempt == 5:
                raise
            time.sleep(5 * (attempt + 1))
            ensure_judge()
    found = {}
    if "top_logprobs" in cp:
        for t in cp["top_logprobs"]:
            found[t["id"]] = math.exp(t["logprob"])
    else:
        for t in cp.get("probs", []):
            tid = t.get("id")
            found[tid if tid is not None else jtok.convert_tokens_to_ids(t["tok_str"])] = t["prob"]
    p = np.array([found.get(i, 0.0) for i in ids], dtype=float)
    return p / p.sum() if p.sum() > 0 else np.full(len(ids), 1.0 / len(ids))

def next_token_probs(prompts, ids):
    ensure_judge()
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

def expected_score(prompts):
    return (next_token_probs(prompts, DIGITS) * np.arange(1, 6)).sum(1)

def judge_systems(systems, with_real=False):
    J, t0 = {}, time.time()
    for name, outs in systems.items():
        J[name] = {"quality": expected_score([quality_prompt(q, a) for q, a in zip(qs, outs)]),
                   "style": expected_score([style_prompt(q, r, a) for q, r, a in zip(qs, refs, outs)])}
        print(f"\n{name}: quality {J[name]['quality'].mean():.3f} | style {J[name]['style'].mean():.3f}  ({time.time()-t0:.0f}s)")
    if with_real:
        J["real_elon"] = {"quality": expected_score([quality_prompt(q, r) for q, r in zip(qs, refs)])}
        print(f"\nreal Elon answers: quality {J['real_elon']['quality'].mean():.3f}")
    return J

def pairwise(x, y, aspect):
    """P(x preferred over y), averaged over both presentation orders."""
    p1 = next_token_probs([pair_prompt(q, a, b, aspect) for q, a, b in zip(qs, x, y)], AB)[:, 0]
    p2 = next_token_probs([pair_prompt(q, b, a, aspect) for q, a, b in zip(qs, x, y)], AB)[:, 1]
    return (p1 + p2) / 2, p1, p2

def pair_all(systems):
    P = {}
    for (x, y) in [("ft", "base"), ("q4", "ft")]:
        for aspect in ("style", "quality"):
            avg, p1, p2 = pairwise(systems[x], systems[y], aspect)
            P[f"{x}_over_{y}_{aspect}"] = {"mean_prob": round(float(avg.mean()), 3),
                                            "win_rate": round(float((avg > 0.5).mean()), 3),
                                            "first_order_mean": round(float(p1.mean()), 3),
                                            "swapped_order_mean": round(float(p2.mean()), 3), "per_item": avg.tolist()}
            print(f"\n{x} over {y} ({aspect}): {P[f'{x}_over_{y}_{aspect}']['mean_prob']}")
    return P

def no_items(P):
    return {k: {kk: vv for kk, vv in v.items() if kk != "per_item"} for k, v in P.items()}

def checkpoint(msg):
    """Upload what is finished so far, so a lost session loses as little as possible."""
    api.upload_folder(folder_path=str(OUT), path_in_repo="training_run/eval_completion", repo_id=HF_REPO_ID,
                      commit_message=msg)
    print("checkpoint uploaded:", msg)

# %% [markdown]
# ## 6. Primary evaluation: judge scores (recomputed) and pairwise comparisons

# %%
t0 = time.time()
ensure_judge()
_t = jtok.apply_chat_template([{"role": "user", "content": quality_prompt(qs[0], refs[0])}], tokenize=False,
                              add_generation_prompt=True)
print("check, P(1..5) for the first real answer:", np.round(_probs_one(_t, DIGITS), 3),
      "(training run: [0.001 0.097 0.527 0.374 0.001])")
JUDGE = judge_systems(SYSTEMS, with_real=True)
REPRO = {f"{k}_{kk}": {"training_run": v, "this_run": round(float(JUDGE[k][kk].mean()), 3)}
         for k, d in TRAINING_RUN["judge_means"].items() for kk, v in d.items()}
print("\nreproducibility of the judge means (training run vs this run):", json.dumps(REPRO, indent=1))
json.dump({k: {kk: [round(float(x), 4) for x in vv] for kk, vv in v.items()} for k, v in JUDGE.items()},
          open(OUT / "judge_primary_per_item.json", "w"))
checkpoint("Evaluation completion: primary judge scores")
PAIR = pair_all(SYSTEMS)
json.dump(PAIR, open(OUT / "pairwise_primary.json", "w"))
print(f"\njudge time {time.time()-t0:.0f}s")
print(json.dumps(no_items(PAIR), indent=1))
checkpoint("Evaluation completion: primary pairwise")

# %% [markdown]
# ## 7. Primary results against the pre-registered decision rules

# %%
def boot_ci(diff, n=10000, seed=SEED):
    rng = np.random.default_rng(seed); diff = np.asarray(diff)
    m = rng.choice(diff, size=(n, len(diff)), replace=True).mean(1)
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]

SIZE_REDUCTION = round(1 - TRAINING_RUN["sizes_gib"]["gguf_q4_k_m"] / TRAINING_RUN["sizes_gib"]["merged_16bit_safetensors"], 3)

def summarize(J, P, auto, gens):
    summary = {}
    for name in gens:
        summary[name] = {"judge_quality": round(float(J[name]["quality"].mean()), 3),
                         "judge_style": round(float(J[name]["style"].mean()), 3), **auto[name],
                         "mean_new_tokens": round(float(np.mean([g["new_tokens"] for g in gens[name]])), 1),
                         "hit_256_token_limit": int(sum(g["hit_limit"] for g in gens[name]))}
    if "real_elon" in J:
        summary["real_elon_judge_quality"] = round(float(J["real_elon"]["quality"].mean()), 3)
    d_style = J["ft"]["style"] - J["base"]["style"]; d_qual = J["ft"]["quality"] - J["base"]["quality"]
    q_qual = J["q4"]["quality"] - J["ft"]["quality"]; q_style = J["q4"]["style"] - J["ft"]["style"]
    dec = {"ft_minus_base_style": {"mean": round(float(d_style.mean()), 3), "ci95": boot_ci(d_style)},
           "ft_minus_base_quality": {"mean": round(float(d_qual.mean()), 3), "ci95": boot_ci(d_qual)},
           "q4_minus_ft_quality": {"mean": round(float(q_qual.mean()), 3), "ci95": boot_ci(q_qual)},
           "q4_minus_ft_style": {"mean": round(float(q_style.mean()), 3), "ci95": boot_ci(q_style)}}
    dec["rule_ft_improves_style"] = bool(dec["ft_minus_base_style"]["ci95"][0] > 0
                                         and P["ft_over_base_style"]["mean_prob"] > 0.5
                                         and auto["ft"]["style_distance"] < auto["base"]["style_distance"])
    dec["rule_ft_keeps_quality"] = bool(dec["ft_minus_base_quality"]["ci95"][0] > -0.30)
    dec["q4_size_reduction"] = SIZE_REDUCTION
    dec["rule_q4_acceptable"] = bool(abs(q_qual.mean()) <= 0.30 and abs(q_style.mean()) <= 0.30 and SIZE_REDUCTION >= 0.60)
    return summary, dec

SUMMARY, DECISION = summarize(JUDGE, PAIR, AUTO, GEN)
print(json.dumps(SUMMARY, indent=1)); print(json.dumps(DECISION, indent=1))

# %% [markdown]
# ### Side-by-side answers (first 6 held-out questions)

# %%
def side_by_side(systems, J, idx):
    for i in idx:
        p = eval_pairs[i]
        print("=" * 110)
        print(f"[{p['id']}]  QUESTION ({p['interviewer']}): {p['question'][:400]}")
        print(f"\nREAL ELON: {p['answer'][:500]}")
        for name in systems:
            print(f"\n{name.upper():5s} (quality {J[name]['quality'][i]:.2f}, style {J[name]['style'][i]:.2f}): "
                  f"{systems[name][i][:600]}")
side_by_side(SYSTEMS, JUDGE, range(6))

# %% [markdown]
# ### Failure cases: lowest-quality fine-tuned answers and repetitive outputs

# %%
order = np.argsort(JUDGE["ft"]["quality"])[:5]
for i in order:
    print("=" * 110)
    print(f"Q: {eval_questions[i][:300]}\nFT (quality {JUDGE['ft']['quality'][i]:.2f}): {SYSTEMS['ft'][i][:700]}")
reps = [i for i, r in enumerate(PER_ITEM["ft"]["rep"]) if r > 0.3]
print("\nrepetitive FT answers:", len(reps), reps[:10])

# %%
def per_question(systems, J, P, per_item):
    return [{"id": p["id"], "question": p["question"], "real_answer": p["answer"],
             **{f"{n}_answer": systems[n][i] for n in systems},
             **{f"{n}_judge_quality": round(float(J[n]["quality"][i]), 3) for n in systems},
             **{f"{n}_judge_style": round(float(J[n]["style"][i]), 3) for n in systems},
             **{f"{n}_embed_cos": round(per_item[n]["cos"][i], 4) for n in systems},
             **{f"{n}_4gram_repetition": round(per_item[n]["rep"][i], 3) for n in systems},
             **{f"pair_{k}": round(v["per_item"][i], 3) for k, v in P.items()}}
            for i, p in enumerate(eval_pairs)]

JUDGE_INFO = {"judge_model": "Llama-3.1-8B-Instruct", "gguf_repo": JUDGE_GGUF_REPO, "gguf_file": JUDGE_GGUF_FILE,
              "runtime": f"llama.cpp llama-server ({LLAMA_BUILD}), all layers on {ENV['gpu']}",
              "tokenizer": JUDGE_TOKENIZER, "scoring": "expected value of next-token probabilities over 1..5 / A,B"}
RESULTS = {"status": "primary evaluation, pre-registered (eval/EVAL_PLAN.md)", "env": ENV, "training_run": TRAINING_RUN,
           "train": TRAIN_RECORD, "judge": JUDGE_INFO, "judge_reproducibility": REPRO,
           "auto_metrics": AUTO, "summary": SUMMARY, "decision": DECISION, "pairwise": no_items(PAIR),
           "eval_ids": [p["id"] for p in eval_pairs],
           "decoding": {"temperature": 0, "max_new_tokens": MAX_NEW_TOKENS, "repetition_penalty": 1.0}}
json.dump(RESULTS, open(OUT / "results.json", "w"), indent=1, default=str)
json.dump(per_question(SYSTEMS, JUDGE, PAIR, PER_ITEM), open(OUT / "eval_per_question.json", "w"), indent=1, ensure_ascii=False)
stop_server(JUDGE_SRV["p"]); JUDGE_SRV["p"] = None
checkpoint("Evaluation completion: primary results")

# %% [markdown]
# ## 8. Secondary evaluation (post-hoc): API decoding, temperature 0 with `repeat_penalty 1.1`
# Base and fine-tuned as **F16 GGUF** (unquantized weights) and the published **Q4_K_M**, all on llama.cpp.
# The fine-tuned F16 model is rebuilt from the saved LoRA adapter (merge in fp16 → GGUF F16 with the same converter
# commit); a greedy control run on 40 questions checks that it reproduces the training run's F16 answers.

# %%
base_dir = snapshot_download(BASE_MODEL)
BASE_GGUF, FT_GGUF = WORK / "base.F16.gguf", WORK / f"{MODEL_NAME}.F16.gguf"
sh(f"python {LLAMA_SRC}/convert_hf_to_gguf.py {base_dir} --outtype f16 --outfile {BASE_GGUF} 2>&1 | tail -n 2")

from transformers import AutoModelForCausalLM
from peft import PeftModel
MERGED = WORK / "merged_16bit"
_base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float16, device_map={"": 0})
_m = PeftModel.from_pretrained(_base, str(RUN_DIR / "lora_adapter")).merge_and_unload()
_m.save_pretrained(str(MERGED), safe_serialization=True); tokenizer.save_pretrained(str(MERGED))
del _m, _base; gc.collect(); torch.cuda.empty_cache()
sh(f"python {LLAMA_SRC}/convert_hf_to_gguf.py {MERGED} --outtype f16 --outfile {FT_GGUF} 2>&1 | tail -n 2")
shutil.rmtree(MERGED, ignore_errors=True)

def generate(port, questions, rp, parallel=4):
    def one(q):
        for attempt in range(4):
            try:
                r = requests.post(f"http://127.0.0.1:{port}/completion", json={
                    "prompt": chat_prompt(q), "n_predict": MAX_NEW_TOKENS, "temperature": 0.0, "top_k": 1,
                    "repeat_penalty": rp, "repeat_last_n": RP_LAST_N, "seed": SEED,
                    "stop": ["<|im_end|>", "<|endoftext|>"], "cache_prompt": False}, timeout=900).json()
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(10)
        t = r["timings"]
        return {"answer": r["content"].strip(), "new_tokens": t["predicted_n"],
                "hit_limit": t["predicted_n"] >= MAX_NEW_TOKENS}
    with cf.ThreadPoolExecutor(parallel) as ex:
        return list(ex.map(one, questions))

def same20(a, b):
    return round(float(np.mean([x.split()[:20] == y.split()[:20] for x, y in zip(a, b)])), 3)

GEN_RP, CONTROL = {}, {}
t0 = time.time()
for name, gguf in [("base", BASE_GGUF), ("ft", FT_GGUF), ("q4", Q4_PATH)]:
    srv = start_server(gguf, 8083, ctx=8192, n_parallel=4, name=f"gen_{name}")
    if name == "ft":    # control: greedy, no penalty, one request at a time, vs the training run's F16 GGUF answers
        ctl = generate(8083, eval_questions[:len(f16_gen)], rp=1.0, parallel=1)
        CONTROL["rebuilt_ft_f16_vs_training_run_f16_identical_first_20_words"] = same20([g["answer"] for g in ctl], [g["answer"] for g in f16_gen])
    if name == "q4":    # control: same Q4 file, this llama.cpp build vs the training run's build
        ctl = generate(8083, eval_questions[:40], rp=1.0, parallel=1)
        CONTROL["q4_this_build_vs_training_run_identical_first_20_words(40)"] = same20([g["answer"] for g in ctl], SYSTEMS["q4"][:40])
    GEN_RP[name] = generate(8083, eval_questions, rp=RP)
    stop_server(srv)
    json.dump(GEN_RP[name], open(OUT / f"gen_{name}_rp.json", "w"), indent=1, ensure_ascii=False)
    print(f"{name}: generated in {time.time()-t0:.0f}s")
print("controls:", json.dumps(CONTROL, indent=1))
SYSTEMS_RP = {n: [g["answer"] for g in GEN_RP[n]] for n in GEN_RP}
checkpoint("Evaluation completion: secondary answers (repeat_penalty 1.1)")

# %%
AUTO_RP, PER_ITEM_RP = auto_metrics(SYSTEMS_RP)
print(json.dumps(AUTO_RP, indent=1))
t0 = time.time()
JUDGE_RP = judge_systems(SYSTEMS_RP)
PAIR_RP = pair_all(SYSTEMS_RP)
print(f"\njudge time {time.time()-t0:.0f}s")
stop_server(JUDGE_SRV["p"]); JUDGE_SRV["p"] = None
SUMMARY_RP, DECISION_RP = summarize(JUDGE_RP, PAIR_RP, AUTO_RP, GEN_RP)
print(json.dumps(SUMMARY_RP, indent=1)); print(json.dumps(DECISION_RP, indent=1))
print(json.dumps(no_items(PAIR_RP), indent=1))

# %% [markdown]
# ### Secondary: side-by-side answers (same 6 questions)

# %%
side_by_side(SYSTEMS_RP, JUDGE_RP, range(6))

# %%
json.dump({"status": "secondary, POST-HOC (not pre-registered)", "env": ENV, "judge": JUDGE_INFO,
           "decoding": {"temperature": 0, "top_k": 1, "repeat_penalty": RP, "repeat_last_n": RP_LAST_N,
                        "max_new_tokens": MAX_NEW_TOKENS, "runtime": "llama.cpp, base/ft F16 GGUF, Q4_K_M GGUF"},
           "controls": CONTROL, "auto_metrics": AUTO_RP, "summary": SUMMARY_RP, "decision": DECISION_RP,
           "pairwise": no_items(PAIR_RP)}, open(OUT / "secondary_rp_results.json", "w"), indent=1, default=str)
json.dump(per_question(SYSTEMS_RP, JUDGE_RP, PAIR_RP, PER_ITEM_RP), open(OUT / "eval_per_question_rp.json", "w"),
          indent=1, ensure_ascii=False)
print("outputs:", sorted(f.name for f in OUT.iterdir()))
print(f"total runtime: {(time.time()-RUN_START)/60:.1f} min")

# %% [markdown]
# ## 9. Upload the outputs and this executed notebook to Hugging Face (`training_run/eval_completion/`)

# %%
from google.colab import _message
ipynb = _message.blocking_request("get_ipynb", timeout_sec=300)["ipynb"]
json.dump(ipynb, open(OUT / "notebook_eval_completion_executed.ipynb", "w"), ensure_ascii=False)
checkpoint("Evaluation completion: final outputs and executed notebook")
print(f"https://huggingface.co/{HF_REPO_ID}/tree/main/training_run/eval_completion")
