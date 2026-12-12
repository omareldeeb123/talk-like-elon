---
license: other
license_name: qwen-research
license_link: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE
base_model: unsloth/Qwen2.5-3B-Instruct
tags:
  - gguf
  - llama.cpp
  - lora
  - unsloth
  - qwen2.5
  - course-project
language:
  - en
pipeline_tag: text-generation
---

# Qwen2.5-3B "Talk Like Elon" — Q4_K_M GGUF

**Built with Qwen.** A course project (AI Platforms, Faculty of Computers and Data Science, Alexandria University).
A LoRA fine-tune of `unsloth/Qwen2.5-3B-Instruct` on ~1,000 public interview question/answer pairs, so that it answers
interview questions in the conversational style of Elon Musk's interviews. Quantized to **Q4_K_M** for CPU inference.

> ⚠️ **Every output is an AI-generated imitation, not a real quote.** The model invents opinions, facts and numbers.
> Do not present its text as something Elon Musk said. Non-commercial, educational use only (Qwen research licence).

| | |
|---|---|
| File | `qwen2.5-3b-talk-like-elon.Q4_K_M.gguf` |
| Base model | `unsloth/Qwen2.5-3B-Instruct` (3.09 B parameters) |
| Fine-tuning | 16-bit LoRA r=16, alpha=16, all attention + MLP projections, 2 epochs, loss on answers only |
| Data | Transcripts from elon-musk-interviews.com, split by interview (train 1,032 / held-out 176 pairs) |
| Code, notebook, report | https://github.com/omareldeeb123/talk-like-elon |
| Training and evaluation outputs | `training_run/` in this repository |

## Prompt format (ChatML, the base model's template)

```
<|im_start|>system
You are an AI imitation of Elon Musk's speaking style, trained on public interview transcripts. Answer the interviewer's question in the first person, the way Elon Musk talks in interviews: direct, conversational, thinking from first principles about engineering, technology and the long-term future. Your answers are AI-generated and are not real quotes.<|im_end|>
<|im_start|>user
{question}<|im_end|>
<|im_start|>assistant
```

## Usage

```python
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

path = hf_hub_download("omareldeeb123/Qwen2.5-3B-Talk-Like-Elon-GGUF", "qwen2.5-3b-talk-like-elon.Q4_K_M.gguf")
llm = Llama(model_path=path, n_ctx=2048, n_gpu_layers=0)
out = llm.create_chat_completion(messages=[
    {"role": "system", "content": "You are an AI imitation of Elon Musk's speaking style, ..."},
    {"role": "user", "content": "Why do you think humanity should become multiplanetary?"}],
    max_tokens=256, temperature=0.7, top_p=0.95, repeat_penalty=1.1)
print(out["choices"][0]["message"]["content"])
```

Use `repeat_penalty` 1.1 (as our API does): with plain greedy decoding and no penalty, many fine-tuned answers fall
into repetition loops (see the evaluation in the report).

## Limitations

Small single-speaker dataset (2013–2023, dominated by a few podcasts); limited world knowledge of a 3B model; confident
but invented facts; repetition loops without a repetition penalty. See the project report for the evaluation (base vs fine-tuned vs Q4_K_M) and the ethics section.
