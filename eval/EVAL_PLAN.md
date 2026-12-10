# Evaluation plan (written before any model output was generated)

This file fixes the evaluation method and the decision rules **before** results
exist, so the conclusions in the report cannot be tuned to the numbers.

## Systems compared

| Tag | System | Runtime |
|-----|--------|---------|
| `base` | `unsloth/Qwen2.5-3B-Instruct`, original instruction-tuned weights, 16-bit | Hugging Face transformers on the training GPU |
| `ft` | the same base + our LoRA adapter, 16-bit, **before** GGUF quantization | Hugging Face transformers on the training GPU |
| `q4` | our merged model exported to GGUF and quantized to **Q4_K_M** | llama.cpp (`llama-server`) on the training GPU |
| `f16gguf` (control) | our merged model exported to GGUF at F16 (no quantization) | llama.cpp, same GPU — isolates the quantization effect from the runtime change |

## Held-out questions

All questions of the `eval` split of `data/elon_qa.json` (whole interviews held out, never
seen in training). The control `f16gguf` is run on the first 40 eval questions only.

## Identical prompting and decoding for every system

* same system prompt (`SYSTEM_PROMPT`, identical to `app/config.py`), one user turn, no history
* same chat template: the Qwen2.5 ChatML string produced by the tokenizer's chat template;
  for llama.cpp the *same string* is sent as a raw prompt, stop at `<|im_end|>`
* greedy decoding (temperature 0), `max_new_tokens = 256`, no repetition penalty

## Criteria

### A. Answer quality (independent of whose voice it is)
1. **Judge quality score (1–5)** — an open LLM judge from a *different model family* than the
   base model (`Llama-3.1-8B-Instruct`, 4-bit) rates relevance, coherence, specificity and the
   absence of repetition/obvious errors. It does not see which system wrote the answer. The score
   is the expected value of the judge's next-token distribution over the digits 1–5 (G-Eval style),
   which is deterministic and needs no output parsing.
2. **Reference similarity** — cosine similarity between sentence embeddings
   (`all-MiniLM-L6-v2`) of the generated answer and the real held-out answer, and ROUGE-L F1.
   This measures whether the answer goes in the direction Elon actually went.
3. **Pairwise quality preference** `ft` vs `base` and `ft` vs `q4`: the judge sees both answers in
   both orders (A/B swapped) and the two probabilities are averaged to cancel position bias.

### B. Resemblance to the interview style
1. **Judge style score (1–5)** — the judge sees the real held-out answer as a style reference and
   rates how much the candidate sounds like Elon Musk speaking in a live interview (spoken,
   first-person, conversational) rather than a written assistant answer; it is told to ignore
   factual agreement.
2. **Pairwise style preference**, both orders, as above.
3. **Stylometric distance** to the real held-out answers, from transparent features computed per
   answer: length in words, Markdown/list formatting rate, assistant-phrase rate
   ("as an AI", "great question", "here are", "in summary", ...), first-person-singular rate,
   spoken discourse-marker rate ("I mean", "you know", "basically", "sort of", "I think", ...).
   Distance = mean over features of |mean(system) − mean(real)| / std(real). Lower is better.

### C. Quantization (`ft` → `q4`)
* size on disk of each artifact (adapter, merged 16-bit safetensors, F16 GGUF, Q4_K_M GGUF)
* quality and style as in A/B, plus the embedding similarity between `ft` and `q4` answers
* speed: decode tokens/s and prompt tokens/s on the same GPU, and `llama-bench` on the same CPU
  for F16 GGUF vs Q4_K_M; HF transformers 16-bit speed is reported separately with the runtime
  difference stated

## Decision rules (fixed in advance)

* **Fine-tuning improves style** if all hold: mean judge-style(`ft`) > mean judge-style(`base`)
  with the 95 % paired-bootstrap CI of the difference above 0; pairwise style win-rate of `ft`
  over `base` > 0.5; stylometric distance(`ft`) < distance(`base`).
* **Fine-tuning keeps answer quality** if the 95 % CI lower bound of
  judge-quality(`ft`) − judge-quality(`base`) is above −0.30. Otherwise we report a quality loss.
* **Q4_K_M is acceptable** if |judge-quality(`q4`) − judge-quality(`ft`)| ≤ 0.30 and
  |judge-style(`q4`) − judge-style(`ft`)| ≤ 0.30 (means), with a size reduction ≥ 60 %
  vs the 16-bit merged model.

Whatever the outcome, the measured numbers are reported as they are, including when the
fine-tuned model is worse than the base model on some criterion.

## Known limitations of this method
* An 8B judge is noisy and may reward length or fluency; the pairwise both-order design and the
  reference-based and stylometric metrics are there to cross-check it.
* No human ratings were collected; all scores are automatic.
* Embedding/ROUGE similarity to one real answer underrates valid answers that take another angle.
