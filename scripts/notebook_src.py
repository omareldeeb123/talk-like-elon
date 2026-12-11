# %% [markdown]
# # Talk Like Elon — fine-tuning, evaluation and Q4_K_M export
#
# **AI Platforms course project, Alexandria University (Fall 2026).**
#
# This notebook contains all training work. It was executed on a free **Google Colab T4 GPU**, and the saved outputs
# below are the evidence of that run. Graders do not need to run it again. The free GPU quota ran out during the last
# evaluation step (pairwise judge comparisons, section 13); that step was completed from this run's saved artifacts in
# `eval/eval_completion.ipynb` (see the note after section 13).
#
# Pipeline in this notebook:
# 1. load our dataset `data/elon_qa.json` (built by `scripts/build_dataset.py` from elon-musk-interviews.com)
# 2. generate answers with the **original base model** on the held-out questions
# 3. fine-tune the base model with **Unsloth LoRA** (16-bit LoRA, loss on answer tokens only)
# 4. generate answers with the **fine-tuned model before quantization**
# 5. merge → GGUF F16 → **Q4_K_M** with llama.cpp, then generate with the quantized model
# 6. measure size and speed, score all systems as fixed in `eval/EVAL_PLAN.md`
#
# The same system prompt and chat template are used for training, every evaluation run and the FastAPI service.

# %%
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"          # Kaggle T4 x2: use one GPU
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys, json, time, platform, subprocess, random, re, gc, shutil, hashlib, pathlib, datetime

RUN_START = time.time()
SEED = 3407
BASE_MODEL = "unsloth/Qwen2.5-3B-Instruct"
JUDGE_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_NAME = "qwen2.5-3b-talk-like-elon"
GGUF_Q4 = f"{MODEL_NAME}.Q4_K_M.gguf"
GGUF_F16 = f"{MODEL_NAME}.F16.gguf"
SYSTEM_PROMPT = (
    "You are an AI imitation of Elon Musk's speaking style, trained on public interview transcripts. "
    "Answer the interviewer's question in the first person, the way Elon Musk talks in interviews: "
    "direct, conversational, thinking from first principles about engineering, technology and the "
    "long-term future. Your answers are AI-generated and are not real quotes."
)
MAX_SEQ_LEN = 1024
MAX_NEW_TOKENS = 256
F16_SUBSET = 40          # control run of the unquantized GGUF
SPEED_SUBSET = 10        # batch-1 timing prompts

IN_KAGGLE = os.path.exists("/kaggle")
IN_COLAB = "google.colab" in sys.modules
OUT = pathlib.Path("/kaggle/working/outputs" if IN_KAGGLE else "/content/outputs" if IN_COLAB else "outputs")
WORK = pathlib.Path("/tmp/work")              # large intermediates (not kept)
OUT.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
random.seed(SEED)
print("start (UTC):", datetime.datetime.utcnow().isoformat(timespec="seconds"))
print("python", sys.version.split()[0], "| colab:", IN_COLAB, "| kaggle:", IN_KAGGLE)

# %% [markdown]
# ## 1. Install packages
# Unsloth (training), sentence-transformers / rouge-score (evaluation). llama.cpp is compiled with CUDA
# **in the background** while the model trains, because we need it later for GGUF conversion,
# Q4_K_M quantization and quantized inference.

# %%
def sh(cmd, check=True):
    print("$", cmd)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    out = (r.stdout + r.stderr).strip()
    if out:
        print(out[-3000:])
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}")
    return r

sh("pip install -q unsloth 2>&1 | tail -n 3", check=False)
sh("pip install -q rouge_score sentence-transformers cmake 2>&1 | tail -n 3", check=False)

# %%
LLAMA_DIR = pathlib.Path("/tmp/llama.cpp")
if not LLAMA_DIR.exists():
    sh(f"git clone --depth 1 https://github.com/ggml-org/llama.cpp {LLAMA_DIR}")
LLAMA_COMMIT = sh(f"git -C {LLAMA_DIR} rev-parse HEAD").stdout.strip()
build_log = open(WORK / "llama_build.log", "w")
build_proc = subprocess.Popen(
    f"cd {LLAMA_DIR} && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 "
    f"-DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release && "
    f"cmake --build build -j 4 --target llama-server llama-quantize llama-bench",
    shell=True, stdout=build_log, stderr=subprocess.STDOUT)
print("llama.cpp commit:", LLAMA_COMMIT, "| build started in background, pid", build_proc.pid)

# %% [markdown]
# ## 2. Environment record

# %%
import torch, transformers, trl, peft, unsloth
from importlib.metadata import version as _v
gpu = torch.cuda.get_device_properties(0)
ENV = {
    "gpu": torch.cuda.get_device_name(0),
    "gpu_vram_gb": round(gpu.total_memory / 1024**3, 1),
    "cuda": torch.version.cuda,
    "cpu": platform.processor() or platform.machine(),
    "cpu_count": os.cpu_count(),
    "python": sys.version.split()[0],
    "torch": torch.__version__, "transformers": transformers.__version__, "trl": trl.__version__,
    "peft": peft.__version__, "unsloth": _v("unsloth"),
    "bitsandbytes": _v("bitsandbytes"), "datasets": _v("datasets"),
    "llama_cpp_commit": LLAMA_COMMIT, "seed": SEED, "base_model": BASE_MODEL,
}
sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv", check=False)
print(json.dumps(ENV, indent=1))

# %% [markdown]
# ## 3. Dataset
# `data/elon_qa.json` is a flat list of question/answer pairs with `split` = `train` / `eval`.
# The split was made **by interview** (no interview appears in both), so the evaluation questions
# and their real answers are never seen in training.

# %%
import urllib.request
DATA_URL = "https://raw.githubusercontent.com/omareldeeb123/talk-like-elon/main/data/elon_qa.json"
CANDIDATES = ["data/elon_qa.json", "../data/elon_qa.json", *map(str, pathlib.Path("/kaggle/input").glob("**/elon_qa.json"))]
DATA_PATH = next((p for p in CANDIDATES if os.path.exists(p)), None)
if DATA_PATH is None:                      # Colab: take the dataset from our public GitHub repository
    DATA_PATH = str(WORK / "elon_qa.json")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
print("sha256:", hashlib.sha256(open(DATA_PATH, "rb").read()).hexdigest())
print("dataset:", DATA_PATH)
pairs = json.load(open(DATA_PATH))
train_pairs = [p for p in pairs if p["split"] == "train"]
eval_pairs = [p for p in pairs if p["split"] == "eval"]
print(f"total {len(pairs)} | train {len(train_pairs)} | eval {len(eval_pairs)}")
print("train interviews:", len({p['interview_id'] for p in train_pairs}),
      "| eval interviews:", sorted({p['interview_id'] for p in eval_pairs}))
assert not ({p["interview_id"] for p in train_pairs} & {p["interview_id"] for p in eval_pairs})
_norm = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
assert not ({_norm(p["answer"]) for p in train_pairs} & {_norm(p["answer"]) for p in eval_pairs})
print("no interview or answer overlap between train and eval: OK")
print("\nexample pair:\nQ:", train_pairs[5]["question"], "\nA:", train_pairs[5]["answer"][:400])

# %% [markdown]
# ## 4. Base model and chat template
# Base model: **`unsloth/Qwen2.5-3B-Instruct`** (3.1 B parameters). Loaded in 16-bit, because we train a
# 16-bit LoRA and want the "before quantization" model to really be unquantized.
# The model's own ChatML template is used everywhere:
# `<|im_start|>system … <|im_end|> <|im_start|>user … <|im_end|> <|im_start|>assistant …`

# %%
from unsloth import FastLanguageModel
t0 = time.time()
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL, max_seq_length=MAX_SEQ_LEN, dtype=None, load_in_4bit=False)
print(f"loaded in {time.time()-t0:.0f}s | dtype {model.dtype} | params {sum(p.numel() for p in model.parameters())/1e9:.2f} B")

def chat_prompt(question):
    """Prompt string for generation — identical for HF, llama.cpp and the FastAPI service."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def chat_example(q, a):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q},
            {"role": "assistant", "content": a}]
    return tokenizer.apply_chat_template(msgs, tokenize=False)

print(chat_example("What do you think about Mars?", "Well, I think we need to become multiplanetary."))

# %% [markdown]
# ## 5. Generation helper (HF transformers, greedy)

# %%
def hf_generate(model, questions, batch_size=8, max_new_tokens=MAX_NEW_TOKENS):
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"
    outs = []
    for i in range(0, len(questions), batch_size):
        batch = questions[i:i + batch_size]
        enc = tokenizer([chat_prompt(q) for q in batch], return_tensors="pt", padding=True,
                        add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 repetition_penalty=1.0, pad_token_id=tokenizer.pad_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            ids = row.tolist()
            n = next((k for k, t in enumerate(ids) if t in (tokenizer.eos_token_id, tokenizer.pad_token_id)), len(ids))
            outs.append({"answer": tokenizer.decode(ids[:n], skip_special_tokens=True).strip(),
                         "new_tokens": n, "hit_limit": n >= max_new_tokens})
        print(f"  {min(i+batch_size, len(questions))}/{len(questions)}", end="\r")
    return outs

def hf_speed(model, questions):
    """batch-1 greedy timing: decode tokens/s including prompt processing."""
    FastLanguageModel.for_inference(model)
    rows = []
    for q in questions:
        enc = tokenizer([chat_prompt(q)], return_tensors="pt", add_special_tokens=False).to("cuda")
        torch.cuda.synchronize(); t = time.perf_counter()
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize(); dt = time.perf_counter() - t
        n = g.shape[1] - enc["input_ids"].shape[1]
        rows.append({"prompt_tokens": enc["input_ids"].shape[1], "new_tokens": n, "seconds": dt})
    return {"runtime": "transformers fp16, batch 1", "prompts": len(rows),
            "new_tokens": sum(r["new_tokens"] for r in rows), "seconds": round(sum(r["seconds"] for r in rows), 2),
            "tokens_per_s": round(sum(r["new_tokens"] for r in rows) / sum(r["seconds"] for r in rows), 2)}

eval_questions = [p["question"] for p in eval_pairs]

# %% [markdown]
# ## 6. Base model answers on the held-out questions (before any training)

# %%
t0 = time.time()
base_gen = hf_generate(model, eval_questions)
print(f"\nbase generation: {time.time()-t0:.0f}s for {len(base_gen)} questions")
json.dump(base_gen, open(OUT / "gen_base.json", "w"), indent=1, ensure_ascii=False)
for p, g in list(zip(eval_pairs, base_gen))[:2]:
    print("\nQ:", p["question"][:200], "\nBASE:", g["answer"][:500])

# %% [markdown]
# ## 7. LoRA fine-tuning with Unsloth
# * LoRA rank 16, alpha 16, dropout 0, on all attention and MLP projections
# * 16-bit base weights (no 4-bit QLoRA), Unsloth gradient checkpointing
# * loss only on the assistant (Elon) tokens via `train_on_responses_only`
# * 2 epochs, effective batch 16, LR 2e-4 linear decay with 5 % warm-up, AdamW 8-bit, seed 3407
# * the held-out split is used **only** to log an evaluation loss, never for training or checkpoint selection

# %%
LORA = dict(r=16, lora_alpha=16, lora_dropout=0.0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = FastLanguageModel.get_peft_model(model, **LORA, use_gradient_checkpointing="unsloth",
                                         random_state=SEED, use_rslora=False, loftq_config=None)
FastLanguageModel.for_training(model)
model.print_trainable_parameters()

from datasets import Dataset
train_ds = Dataset.from_list([{"text": chat_example(p["question"], p["answer"])} for p in train_pairs])
eval_ds = Dataset.from_list([{"text": chat_example(p["question"], p["answer"])} for p in eval_pairs])
lens = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in train_ds["text"]]
print(f"train tokens per example: mean {sum(lens)/len(lens):.0f}, max {max(lens)}, >{MAX_SEQ_LEN}: {sum(l > MAX_SEQ_LEN for l in lens)}")

# %%
from trl import SFTTrainer, SFTConfig
from unsloth import is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only
import inspect
HP = dict(per_device_train_batch_size=4, gradient_accumulation_steps=4, num_train_epochs=2,
          learning_rate=2e-4, lr_scheduler_type="linear", warmup_ratio=0.05, weight_decay=0.01,
          optim="adamw_8bit", seed=SEED, max_seq_len=MAX_SEQ_LEN)
cfg_kwargs = dict(
    output_dir=str(WORK / "trainer"), dataset_text_field="text", packing=False,
    per_device_train_batch_size=HP["per_device_train_batch_size"],
    gradient_accumulation_steps=HP["gradient_accumulation_steps"], num_train_epochs=HP["num_train_epochs"],
    learning_rate=HP["learning_rate"], lr_scheduler_type=HP["lr_scheduler_type"], warmup_ratio=HP["warmup_ratio"],
    weight_decay=HP["weight_decay"], optim=HP["optim"], seed=SEED, logging_steps=1,
    eval_strategy="steps", eval_steps=10, per_device_eval_batch_size=8,
    fp16=not is_bfloat16_supported(), bf16=is_bfloat16_supported(),
    save_strategy="no", report_to="none", dataset_num_proc=2)
_fields = inspect.signature(SFTConfig.__init__).parameters
cfg_kwargs["max_length" if "max_length" in _fields else "max_seq_length"] = MAX_SEQ_LEN
trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=train_ds, eval_dataset=eval_ds,
                     args=SFTConfig(**cfg_kwargs))
trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                  response_part="<|im_start|>assistant\n")
# show that only the answer tokens carry loss
_lab = trainer.train_dataset[0]["labels"]
print("masked example (answer tokens only):",
      tokenizer.decode([t for t in _lab if t != -100])[:300])

# %%
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
train_result = trainer.train()
TRAIN_SECONDS = time.time() - t0
TRAIN_STEPS = trainer.state.global_step
print(f"training time: {TRAIN_SECONDS/60:.1f} min | steps {TRAIN_STEPS} | "
      f"peak VRAM {torch.cuda.max_memory_reserved()/1024**3:.1f} GB")
print(train_result.metrics)

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display
hist = trainer.state.log_history
train_log = [(h["step"], h["loss"]) for h in hist if "loss" in h]
eval_log = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
json.dump({"train": train_log, "eval": eval_log}, open(OUT / "loss_history.json", "w"))
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
ax.plot(*zip(*train_log), color="#1f77b4", lw=1, alpha=0.45, label="training loss (per step)")
w = 5
smooth = [sum(l for _, l in train_log[max(0, i-w+1):i+1]) / len(train_log[max(0, i-w+1):i+1]) for i in range(len(train_log))]
ax.plot([s for s, _ in train_log], smooth, color="#1f77b4", lw=2, label="training loss (5-step mean)")
ax.plot(*zip(*eval_log), "o-", color="#d62728", lw=2, ms=4, label="held-out eval loss")
steps_per_epoch = TRAIN_STEPS / HP["num_train_epochs"]
ax.axvline(steps_per_epoch, color="grey", ls="--", lw=1); ax.text(steps_per_epoch, ax.get_ylim()[1]*0.98, " epoch 2", va="top", color="grey")
ax.set_xlabel("optimizer step"); ax.set_ylabel("cross-entropy loss (answer tokens)")
ax.set_title(f"LoRA fine-tuning of {BASE_MODEL} on {len(train_pairs)} Elon Musk answers")
ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "loss_curve.png"); plt.close(fig)
display(Image(str(OUT / "loss_curve.png")))
print("first/last train loss:", train_log[0][1], train_log[-1][1], "| eval loss first/last:", eval_log[0][1], eval_log[-1][1])

# %%
ADAPTER_DIR = OUT / "lora_adapter"
model.save_pretrained(str(ADAPTER_DIR)); tokenizer.save_pretrained(str(ADAPTER_DIR))
TRAIN_RECORD = {**ENV, "lora": LORA, "hyperparameters": HP, "train_examples": len(train_pairs),
                "eval_examples": len(eval_pairs), "steps": TRAIN_STEPS,
                "train_minutes": round(TRAIN_SECONDS / 60, 2), "final_train_loss": train_log[-1][1],
                "final_eval_loss": eval_log[-1][1], "train_metrics": train_result.metrics,
                "system_prompt": SYSTEM_PROMPT}
json.dump(TRAIN_RECORD, open(OUT / "train_record.json", "w"), indent=1)
print(json.dumps(TRAIN_RECORD, indent=1, default=str))

# %% [markdown]
# ## 8. Fine-tuned model answers (16-bit, before quantization)

# %%
t0 = time.time()
ft_gen = hf_generate(model, eval_questions)
print(f"\nfine-tuned generation: {time.time()-t0:.0f}s")
json.dump(ft_gen, open(OUT / "gen_ft.json", "w"), indent=1, ensure_ascii=False)
SPEED = {"hf_ft_fp16_gpu": hf_speed(model, eval_questions[:SPEED_SUBSET])}
print(SPEED)
for p, b, f in list(zip(eval_pairs, base_gen, ft_gen))[:3]:
    print("\nQ:", p["question"][:200], "\nBASE:", b["answer"][:300], "\nFT:  ", f["answer"][:300])

# %% [markdown]
# ## 9. Merge LoRA → 16-bit → GGUF F16 → Q4_K_M (llama.cpp)

# %%
MERGED = WORK / "merged_16bit"
model.save_pretrained_merged(str(MERGED), tokenizer, save_method="merged_16bit")
del model, trainer; gc.collect(); torch.cuda.empty_cache()

def dir_bytes(p):
    return sum(f.stat().st_size for f in pathlib.Path(p).rglob("*") if f.is_file())

build_proc.wait()
print("llama.cpp build exit code:", build_proc.returncode)
print(open(WORK / "llama_build.log").read()[-1500:])
assert build_proc.returncode == 0
BIN = LLAMA_DIR / "build" / "bin"
sh(f"pip install -q {LLAMA_DIR}/gguf-py", check=False)
sh(f"python {LLAMA_DIR}/convert_hf_to_gguf.py {MERGED} --outtype f16 --outfile {WORK/GGUF_F16}")
t0 = time.time()
sh(f"{BIN}/llama-quantize {WORK/GGUF_F16} {OUT/GGUF_Q4} Q4_K_M | tail -n 5")
QUANT_SECONDS = time.time() - t0

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

SIZES = {
    "lora_adapter_dir": dir_bytes(ADAPTER_DIR),
    "merged_16bit_safetensors": sum(f.stat().st_size for f in MERGED.glob("*.safetensors")),
    "gguf_f16": (WORK / GGUF_F16).stat().st_size,
    "gguf_q4_k_m": (OUT / GGUF_Q4).stat().st_size,
}
SIZES_GB = {k: round(v / 1024**3, 3) for k, v in SIZES.items()}
Q4_SHA256 = sha256(OUT / GGUF_Q4)
print("sizes (GiB):", SIZES_GB, "| quantize time", round(QUANT_SECONDS), "s | Q4 sha256", Q4_SHA256)
print(f"Q4_K_M is {100*(1-SIZES['gguf_q4_k_m']/SIZES['merged_16bit_safetensors']):.1f}% smaller than the merged 16-bit model")

# %% [markdown]
# ## 10. Quantized model answers (llama.cpp server, same prompt string, greedy)

# %%
import requests
def start_server(gguf, ngl, port, threads=4):
    log = open(WORK / f"server_{port}.log", "w")
    p = subprocess.Popen([str(BIN / "llama-server"), "-m", str(gguf), "-ngl", str(ngl), "-c", "2048",
                          "--port", str(port), "-t", str(threads), "--seed", str(SEED), "-np", "1"],
                         stdout=log, stderr=subprocess.STDOUT)
    for _ in range(300):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).json().get("status") == "ok":
                return p
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError(open(WORK / f"server_{port}.log").read()[-2000:])

def gguf_generate(port, questions):
    outs = []
    for i, q in enumerate(questions):
        r = requests.post(f"http://127.0.0.1:{port}/completion", json={
            "prompt": chat_prompt(q), "n_predict": MAX_NEW_TOKENS, "temperature": 0.0, "top_k": 1,
            "repeat_penalty": 1.0, "seed": SEED, "stop": ["<|im_end|>", "<|endoftext|>"], "cache_prompt": False},
            timeout=600).json()
        t = r["timings"]
        outs.append({"answer": r["content"].strip(), "new_tokens": t["predicted_n"],
                     "hit_limit": t["predicted_n"] >= MAX_NEW_TOKENS, "prompt_tokens": t["prompt_n"],
                     "prompt_tps": t["prompt_per_second"], "decode_tps": t["predicted_per_second"],
                     "ms": t["prompt_ms"] + t["predicted_ms"]})
        print(f"  {i+1}/{len(questions)}", end="\r")
    return outs

def speed_summary(rows, runtime):
    n = sum(r["new_tokens"] for r in rows); s = sum(r["ms"] for r in rows) / 1000
    return {"runtime": runtime, "prompts": len(rows), "new_tokens": n, "seconds": round(s, 2),
            "tokens_per_s": round(n / s, 2),
            "decode_tps_mean": round(sum(r["decode_tps"] for r in rows) / len(rows), 2),
            "prompt_tps_mean": round(sum(r["prompt_tps"] for r in rows) / len(rows), 2)}

srv = start_server(OUT / GGUF_Q4, ngl=99, port=8081)
t0 = time.time(); q4_gen = gguf_generate(8081, eval_questions); srv.terminate(); srv.wait()
print(f"\nQ4_K_M generation: {time.time()-t0:.0f}s")
json.dump(q4_gen, open(OUT / "gen_q4.json", "w"), indent=1, ensure_ascii=False)
SPEED["gguf_q4_gpu"] = speed_summary(q4_gen[:SPEED_SUBSET], "llama.cpp Q4_K_M, all layers on T4, batch 1")

srv = start_server(WORK / GGUF_F16, ngl=99, port=8082)
f16_gen = gguf_generate(8082, eval_questions[:F16_SUBSET]); srv.terminate(); srv.wait()
json.dump(f16_gen, open(OUT / "gen_f16gguf.json", "w"), indent=1, ensure_ascii=False)
SPEED["gguf_f16_gpu"] = speed_summary(f16_gen[:SPEED_SUBSET], "llama.cpp F16, all layers on T4, batch 1")
print(json.dumps(SPEED, indent=1))

# %% [markdown]
# ### CPU speed, same machine: F16 GGUF vs Q4_K_M (`llama-bench`, no GPU offload)

# %%
CPU_BENCH = {}
for tag, path in [("gguf_f16_cpu", WORK / GGUF_F16), ("gguf_q4_cpu", OUT / GGUF_Q4)]:
    r = sh(f"{BIN}/llama-bench -m {path} -ngl 0 -t {os.cpu_count()} -p 128 -n 64 -r 2 -o json", check=False)
    try:
        rows = json.loads(r.stdout)
        CPU_BENCH[tag] = {("prompt_128_tps" if x["n_prompt"] else "decode_64_tps"): round(x["avg_ts"], 2) for x in rows}
    except Exception as e:
        CPU_BENCH[tag] = {"error": str(e)}
CPU_BENCH["cpu"] = sh("lscpu | grep 'Model name'", check=False).stdout.strip()
CPU_BENCH["threads"] = os.cpu_count()
print(json.dumps(CPU_BENCH, indent=1))

# %% [markdown]
# ## 11. Automatic metrics: reference similarity and stylometry

# %%
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
import numpy as np
refs = [p["answer"] for p in eval_pairs]
SYSTEMS = {"base": [g["answer"] for g in base_gen], "ft": [g["answer"] for g in ft_gen], "q4": [g["answer"] for g in q4_gen]}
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
AUTO, PER_ITEM = {}, {}
for name, outs in SYSTEMS.items():
    E = emb.encode(outs, normalize_embeddings=True, batch_size=64)
    cos = (E * E_ref).sum(1)
    rl = np.array([scorer.score(r, o)["rougeL"].fmeasure for r, o in zip(refs, outs)])
    feats = [style_feats(o) for o in outs]
    means = {k: float(np.mean([f[k] for f in feats])) for k in FEATS}
    dist = float(np.mean([abs(means[k] - ref_mean[k]) / ref_std[k] for k in FEATS]))
    rep = np.array([repetition(o) for o in outs])
    AUTO[name] = {"embed_cos_to_real": round(float(cos.mean()), 4), "rougeL_f1": round(float(rl.mean()), 4),
                  "style_distance": round(dist, 3), **{k: round(v, 3) for k, v in means.items()},
                  "repetitive_answers(4gram_rep>0.3)": int((rep > 0.3).sum())}
    PER_ITEM[name] = {"cos": cos.tolist(), "rougeL": rl.tolist(), "rep": rep.tolist()}
AUTO["real_elon"] = {k: round(v, 3) for k, v in ref_mean.items()}
E_ft = emb.encode(SYSTEMS["ft"], normalize_embeddings=True); E_q4 = emb.encode(SYSTEMS["q4"], normalize_embeddings=True)
AUTO["ft_vs_q4_embed_cos"] = round(float((E_ft * E_q4).sum(1).mean()), 4)
AUTO["ft_vs_q4_identical_first_20_words"] = round(float(np.mean(
    [a.split()[:20] == b.split()[:20] for a, b in zip(SYSTEMS["ft"], SYSTEMS["q4"])])), 3)
f16_ans = [g["answer"] for g in f16_gen]
AUTO["f16gguf_vs_ft_identical_first_20_words(subset)"] = round(float(np.mean(
    [a.split()[:20] == b.split()[:20] for a, b in zip(SYSTEMS["ft"][:F16_SUBSET], f16_ans)])), 3)
del emb; gc.collect(); torch.cuda.empty_cache()
print(json.dumps(AUTO, indent=1))

# %% [markdown]
# ## 12. LLM judge (Llama-3.1-8B-Instruct, 4-bit) — blind absolute and pairwise scores

# %%
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
jtok = AutoTokenizer.from_pretrained(JUDGE_MODEL)
jtok.padding_side = "left"
if jtok.pad_token is None:
    jtok.pad_token = jtok.eos_token
judge = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL, device_map={"": 0}, torch_dtype=torch.float16)
judge.eval()
DIGITS = [jtok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 6)]
AB = [jtok.encode(x, add_special_tokens=False)[0] for x in ("A", "B")]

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

@torch.no_grad()
def next_token_probs(prompts, ids, bs=4):
    res = []
    for i in range(0, len(prompts), bs):
        texts = [jtok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                          add_generation_prompt=True) for p in prompts[i:i+bs]]
        enc = jtok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        logits = judge(**enc).logits[:, -1, :].float()
        res.extend(torch.softmax(logits[:, ids], dim=-1).cpu().numpy())
        print(f"  {min(i+bs, len(prompts))}/{len(prompts)}", end="\r")
    return np.array(res)

def expected_score(prompts):
    p = next_token_probs(prompts, DIGITS)
    return (p * np.arange(1, 6)).sum(1)

qs = eval_questions
JUDGE = {}
t0 = time.time()
for name, outs in SYSTEMS.items():
    JUDGE[name] = {"quality": expected_score([quality_prompt(q, a) for q, a in zip(qs, outs)]),
                   "style": expected_score([style_prompt(q, r, a) for q, r, a in zip(qs, refs, outs)])}
    print(f"\n{name}: quality {JUDGE[name]['quality'].mean():.3f} | style {JUDGE[name]['style'].mean():.3f}")
# calibration: the real held-out answer itself
JUDGE["real_elon"] = {"quality": expected_score([quality_prompt(q, r) for q, r in zip(qs, refs)])}

def pairwise(x, y, aspect):
    """P(x preferred over y), averaged over both presentation orders."""
    p1 = next_token_probs([pair_prompt(q, a, b, aspect) for q, a, b in zip(qs, x, y)], AB)[:, 0]
    p2 = next_token_probs([pair_prompt(q, b, a, aspect) for q, a, b in zip(qs, x, y)], AB)[:, 1]
    return (p1 + p2) / 2, p1, p2

PAIR = {}
for (x, y) in [("ft", "base"), ("q4", "ft")]:
    for aspect in ("style", "quality"):
        avg, p1, p2 = pairwise(SYSTEMS[x], SYSTEMS[y], aspect)
        PAIR[f"{x}_over_{y}_{aspect}"] = {"mean_prob": round(float(avg.mean()), 3),
                                           "win_rate": round(float((avg > 0.5).mean()), 3),
                                           "first_order_mean": round(float(p1.mean()), 3),
                                           "swapped_order_mean": round(float(p2.mean()), 3), "per_item": avg.tolist()}
print(f"\njudge time {time.time()-t0:.0f}s")
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_item"} for k, v in PAIR.items()}, indent=1))
del judge; gc.collect(); torch.cuda.empty_cache()

# %%
# The transformers + bitsandbytes judge above needed ~20 s per batch of 4 on this T4, about 3.5 h in total, so it was stopped.
# Same judge model, prompts and scoring, run on llama.cpp instead; code and reasons in eval/judge_llamacpp.py
!wget -q -O /tmp/judge_llamacpp.py https://raw.githubusercontent.com/omareldeeb123/talk-like-elon/e3b04fb57fd4127acd17fef0802644432a6d5e86/eval/judge_llamacpp.py
%run -i /tmp/judge_llamacpp.py

# %% [markdown]
# ## 13. Results against the pre-registered decision rules

# %%
def boot_ci(diff, n=10000, seed=SEED):
    rng = np.random.default_rng(seed); diff = np.asarray(diff)
    m = rng.choice(diff, size=(n, len(diff)), replace=True).mean(1)
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]

SUMMARY = {}
for name in SYSTEMS:
    SUMMARY[name] = {"judge_quality": round(float(JUDGE[name]["quality"].mean()), 3),
                     "judge_style": round(float(JUDGE[name]["style"].mean()), 3), **AUTO[name],
                     "mean_new_tokens": round(float(np.mean([g["new_tokens"] for g in
                                              {"base": base_gen, "ft": ft_gen, "q4": q4_gen}[name]])), 1),
                     "hit_256_token_limit": int(sum(g["hit_limit"] for g in {"base": base_gen, "ft": ft_gen, "q4": q4_gen}[name]))}
SUMMARY["real_elon_judge_quality"] = round(float(JUDGE["real_elon"]["quality"].mean()), 3)
d_style = JUDGE["ft"]["style"] - JUDGE["base"]["style"]
d_qual = JUDGE["ft"]["quality"] - JUDGE["base"]["quality"]
q_qual = JUDGE["q4"]["quality"] - JUDGE["ft"]["quality"]
q_style = JUDGE["q4"]["style"] - JUDGE["ft"]["style"]
DECISION = {
    "ft_minus_base_style": {"mean": round(float(d_style.mean()), 3), "ci95": boot_ci(d_style)},
    "ft_minus_base_quality": {"mean": round(float(d_qual.mean()), 3), "ci95": boot_ci(d_qual)},
    "q4_minus_ft_quality": {"mean": round(float(q_qual.mean()), 3), "ci95": boot_ci(q_qual)},
    "q4_minus_ft_style": {"mean": round(float(q_style.mean()), 3), "ci95": boot_ci(q_style)},
}
DECISION["rule_ft_improves_style"] = bool(DECISION["ft_minus_base_style"]["ci95"][0] > 0
                                          and PAIR["ft_over_base_style"]["mean_prob"] > 0.5
                                          and AUTO["ft"]["style_distance"] < AUTO["base"]["style_distance"])
DECISION["rule_ft_keeps_quality"] = bool(DECISION["ft_minus_base_quality"]["ci95"][0] > -0.30)
size_red = 1 - SIZES["gguf_q4_k_m"] / SIZES["merged_16bit_safetensors"]
DECISION["q4_size_reduction"] = round(size_red, 3)
DECISION["rule_q4_acceptable"] = bool(abs(q_qual.mean()) <= 0.30 and abs(q_style.mean()) <= 0.30 and size_red >= 0.60)
print(json.dumps(SUMMARY, indent=1)); print(json.dumps(DECISION, indent=1))

# %% [markdown]
# ### Side-by-side answers (first 6 held-out questions)

# %%
for i in range(6):
    p = eval_pairs[i]
    print("=" * 110)
    print(f"[{p['id']}]  QUESTION ({p['interviewer']}): {p['question'][:400]}")
    print(f"\nREAL ELON: {p['answer'][:500]}")
    for name in SYSTEMS:
        print(f"\n{name.upper():5s} (quality {JUDGE[name]['quality'][i]:.2f}, style {JUDGE[name]['style'][i]:.2f}): "
              f"{SYSTEMS[name][i][:600]}")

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
RESULTS = {"env": ENV, "train": TRAIN_RECORD, "sizes_bytes": SIZES, "sizes_gib": SIZES_GB,
           "q4_sha256": Q4_SHA256, "speed_gpu": SPEED, "speed_cpu_llama_bench": CPU_BENCH,
           "auto_metrics": AUTO, "summary": SUMMARY, "decision": DECISION,
           "pairwise": {k: {kk: vv for kk, vv in v.items() if kk != "per_item"} for k, v in PAIR.items()},
           "eval_ids": [p["id"] for p in eval_pairs], "f16_subset": F16_SUBSET,
           "decoding": {"temperature": 0, "max_new_tokens": MAX_NEW_TOKENS, "repetition_penalty": 1.0}}
PER_ITEM_OUT = [{"id": p["id"], "question": p["question"], "real_answer": p["answer"],
                 **{f"{n}_answer": SYSTEMS[n][i] for n in SYSTEMS},
                 **{f"{n}_judge_quality": round(float(JUDGE[n]["quality"][i]), 3) for n in SYSTEMS},
                 **{f"{n}_judge_style": round(float(JUDGE[n]["style"][i]), 3) for n in SYSTEMS},
                 **{f"{n}_embed_cos": round(PER_ITEM[n]["cos"][i], 4) for n in SYSTEMS},
                 "pair_ft_over_base_style": round(PAIR["ft_over_base_style"]["per_item"][i], 3),
                 "pair_ft_over_base_quality": round(PAIR["ft_over_base_quality"]["per_item"][i], 3)}
                for i, p in enumerate(eval_pairs)]
json.dump(RESULTS, open(OUT / "results.json", "w"), indent=1, default=str)
json.dump(PER_ITEM_OUT, open(OUT / "eval_per_question.json", "w"), indent=1, ensure_ascii=False)
shutil.rmtree(WORK / "trainer", ignore_errors=True)
print("outputs:", sorted(f.name for f in OUT.iterdir()))
print(f"total notebook runtime: {(time.time()-RUN_START)/60:.1f} min")

# %% [markdown]
# ### Note: how this run ended and where the evaluation was completed
# * The llama.cpp judge (cell above section 13) finished the per-system scores for base, fine-tuned, Q4_K_M and the
#   real answers, then its server stopped during the pairwise comparisons (`ConnectionError`), and the free Colab GPU
#   quota ran out right after. Section 13 above therefore printed the per-system results and decision values, and the
#   results cell failed on the missing pairwise entry (`KeyError`).
# * Section 14 (Hugging Face upload) had already run earlier in this session, out of order, to secure the
#   Q4_K_M GGUF, the LoRA adapter, every generated answer and the loss history in `training_run/` of our Hugging Face
#   repository; its printed output is not kept in this copy of the notebook.
# * `eval/eval_completion.ipynb` downloads those artifacts, re-scores the same answers with the same judge (it must
#   reproduce the means printed above), runs the pairwise comparisons and the decision rules, and adds a post-hoc
#   evaluation with the API's decoding (`repeat_penalty 1.1`). Nothing is trained again.

# %% [markdown]
# ## 14. Publish the Q4_K_M GGUF to our public Hugging Face repository
# The token is read from a Colab secret (`HF_TOKEN`); it is never written into this notebook.
# Evaluation outputs and a copy of this executed notebook are uploaded to `training_run/` in the same repository.

# %%
HF_REPO_ID = "omareldeeb123/Qwen2.5-3B-Talk-Like-Elon-GGUF"
from huggingface_hub import HfApi
if IN_COLAB:
    from google.colab import userdata, _message
    HF_TOKEN = userdata.get("HF_TOKEN")
    ipynb = _message.blocking_request("get_ipynb", timeout_sec=300)["ipynb"]
    json.dump(ipynb, open(OUT / "notebook_executed.ipynb", "w"), ensure_ascii=False)
else:
    HF_TOKEN = os.environ.get("HF_TOKEN")
api = HfApi(token=HF_TOKEN)
api.create_repo(HF_REPO_ID, repo_type="model", private=False, exist_ok=True)
t0 = time.time()
api.upload_file(path_or_fileobj=str(OUT / GGUF_Q4), path_in_repo=GGUF_Q4, repo_id=HF_REPO_ID,
                commit_message="Add Q4_K_M GGUF of our LoRA fine-tune")
api.upload_folder(folder_path=str(OUT), path_in_repo="training_run", repo_id=HF_REPO_ID,
                  ignore_patterns=["*.gguf"], commit_message="Add training/evaluation outputs")
print(f"uploaded in {time.time()-t0:.0f}s")
remote = {f.path: f.size for f in api.list_repo_tree(HF_REPO_ID, recursive=True, expand=True) if hasattr(f, "size")}
print("remote", GGUF_Q4, remote.get(GGUF_Q4), "bytes | local", (OUT / GGUF_Q4).stat().st_size, "bytes")
assert remote.get(GGUF_Q4) == (OUT / GGUF_Q4).stat().st_size
print(f"https://huggingface.co/{HF_REPO_ID}")
