# Talk Like Elon

Fine-tune a small LLM to answer questions in the style of Elon Musk's interviews, quantize it to
4-bit GGUF, publish it on Hugging Face and serve it with FastAPI from GitHub Codespaces.
AI Platforms course project, Faculty of Computers and Data Science, Alexandria University (Fall 2026).

> Every answer is an **AI-generated imitation**, not a real Elon Musk quote.

| | |
|---|---|
| Model on Hugging Face (public) | <https://huggingface.co/omareldeeb123/Qwen2.5-3B-Talk-Like-Elon-GGUF> |
| Base model | `unsloth/Qwen2.5-3B-Instruct` |
| Quantization | GGUF `Q4_K_M` (`qwen2.5-3b-talk-like-elon.Q4_K_M.gguf`) |
| Report | [`report.pdf`](report.pdf) |
| Training notebook | [`notebook.ipynb`](notebook.ipynb) (executed on a free Colab T4, with outputs) |
| Evaluation completion | [`eval/eval_completion.ipynb`](eval/eval_completion.ipynb) (run on a free Colab T4; its outputs are the JSON files in [`results/eval_completion/`](results/eval_completion)) |

## Run the API

In a GitHub Codespace (Code → Codespaces → Create codespace on `main`), the dev container installs
everything from `requirements.txt` and downloads the model. Then, from the repository root:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Make port 8000 public: in the **Ports** tab, right-click port 8000 → *Port Visibility* → *Public*
(or `gh codespace ports visibility 8000:public -c $CODESPACE_NAME`).
The public URL looks like `https://<codespace-name>-8000.app.github.dev`. Interactive docs: `/docs`.

After a Codespace is stopped and started again, GitHub sets the port back to private: run the `uvicorn`
command again and make port 8000 public again. The first start after a restart can take a few minutes
while the model is read back from disk; `/health` answers as soon as it is loaded.

Locally (Python 3.11+): `pip install -r requirements.txt`, then the same `uvicorn` command.

```bash
curl -s localhost:8000/health
curl -s localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"question": "What do you think about Mars?", "max_new_tokens": 128, "temperature": 0.0, "seed": 42}'
```

## Run the UI

1. Put the public Codespaces URL of port 8000 in [`ui/config.js`](ui/config.js) (`window.API_URL`).
2. `python -m http.server 5500 --directory ui` and open <http://localhost:5500>.

## Results

176 held-out questions from 7 interviews never seen in training; full details in [`report.pdf`](report.pdf).

| System | Judge quality (1–5) | Judge style (1–5) | Repetitive answers |
|---|---|---|---|
| Base, greedy (pre-registered) | 3.99 | 3.07 | 0 |
| Fine-tuned 16-bit, greedy | 2.14 | 1.77 | 112 |
| Fine-tuned Q4_K_M, greedy | 2.11 | 1.79 | 106 |
| Base, `repeat_penalty` 1.1 (post-hoc) | 4.02 | 3.10 | 0 |
| Fine-tuned F16, `repeat_penalty` 1.1 | 3.40 | 2.65 | 1 |
| Fine-tuned Q4_K_M, `repeat_penalty` 1.1 (as deployed) | 3.38 | 2.65 | 2 |

- The fine-tune did **not** beat the base model under the pre-registered rules: with greedy decoding most
  answers loop. With the API's repetition penalty the loops disappear and the answers get closer to the real
  ones by style features (short, spoken, no assistant phrases), but the judge still prefers the base model.
- Q4_K_M keeps quality and style (differences within ±0.03, 95 % CI includes 0) at 1.80 GiB instead of
  5.75 GiB (−69 %), and decodes 2× faster on a T4 and 3.2× faster on CPU than F16.
- Served from Codespaces (4 vCPU): about 4.5 s per answer.

## Repository layout

```
notebook.ipynb            all training work, executed on a free Colab T4 GPU, saved with outputs
eval/eval_completion.ipynb  finishes the evaluation from the run's saved artifacts (no retraining)
report.pdf                final report (9 sections)
requirements.txt          runtime dependencies of the service
data/elon_qa.json         our dataset: 1,208 question/answer pairs with train/eval split
data/dataset_stats.json   counts, exclusions, split details
app/main.py, config.py    FastAPI service (GET /health, POST /chat)
ui/                       web interface (HTML/JS), API URL in ui/config.js
.devcontainer/            Codespaces setup
scripts/                  dataset builder, notebook sources, API smoke test, Codespaces measurements, report builder
results/                  evaluation outputs, Codespaces measurements, UI screenshots, team
eval/EVAL_PLAN.md         evaluation method, fixed before any results existed
tests/                    API contract tests (pytest)
```

## Pipeline walkthrough (for every teammate)

1. **Data** — `scripts/build_dataset.py` downloads the 57 English transcripts of
   elon-musk-interviews.com through the site's public WordPress API, splits each post into speaker
   turns (`<strong>Name:</strong>` paragraphs, unlabeled paragraphs continue the speaker), cleans
   timestamps and translator notes, and pairs every interviewer turn with Elon's reply. Replies to
   co-speakers (Kimbal, Tesla/Neuralink staff, producers), backchannels and context-dependent
   fragments are dropped; duplicates from "all-in-one" re-posts are removed. Whole interviews go to
   either `train` (1,032 pairs) or `eval` (176 pairs, 7 interviews).
2. **Fine-tuning** — `notebook.ipynb` trains a 16-bit LoRA (r=16) on Qwen2.5-3B-Instruct with Unsloth,
   with the model's ChatML template and our system prompt, loss on answer tokens only.
3. **Evaluation** — base vs fine-tuned vs Q4_K_M on the same held-out questions with greedy decoding:
   an LLM judge (Llama-3.1-8B) for quality and style, similarity to the real answer, and stylometry
   (see `eval/EVAL_PLAN.md`). The free GPU quota ran out during the judge's pairwise comparisons, so
   `eval/eval_completion.ipynb` finishes that step from the artifacts the training run saved on Hugging Face,
   and adds a post-hoc run with the API's decoding (`repeat_penalty` 1.1): with plain greedy decoding many
   fine-tuned answers fall into repetition loops.
4. **Quantization** — LoRA merged into 16-bit weights → GGUF F16 → `Q4_K_M` with llama.cpp, uploaded
   to Hugging Face from the notebook.
5. **Serving** — `app/main.py` downloads the GGUF once at startup and runs llama.cpp on CPU;
   each request is independent (temperature as requested, `top_p` 0.95, `repeat_penalty` 1.1).
   `ui/` calls `POST /chat` through the public Codespaces URL.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q tests                                   # contract tests (no model needed)
python scripts/smoke_test_api.py http://localhost:8000   # real model, running server
```

## Team

Team 17.

| Member | Student ID | Main part |
|---|---|---|
| Omar Eldeeb | 23010062 | Coordination, user interface, live demo, README and report assembly |
| Youssef Walaa Saeed | 23011661 | Dataset collection, cleaning, pairing and split |
| Adham Yousry Mostafa Ahmed | 22010462 | Base model choice and LoRA fine-tuning |
| Youssef Fady Makram | 22011659 | Evaluation design, judge, analysis |
| Yousry Hany Mohamed | 2203188 | Quantization, speed/size measurements, Hugging Face |
| Youssef Ezzat Abdelaziz | 2103133 | FastAPI service, Codespaces deployment, contract tests, limitations and ethics |
