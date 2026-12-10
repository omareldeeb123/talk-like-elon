"""Talk Like Elon - FastAPI service.

Downloads our fine-tuned Q4_K_M GGUF from Hugging Face, loads it ONCE at startup and
answers each question independently (no conversation history) on the CPU with llama.cpp.

Start from the repository root:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import logging
import os
import random
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr, field_validator

from app import config

log = logging.getLogger("talk_like_elon")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Qwen2.5 ChatML template - identical to tokenizer.apply_chat_template used in training.
PROMPT_PREFIX = f"<|im_start|>system\n{config.SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
PROMPT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
STOP = ["<|im_end|>", "<|endoftext|>"]
SPECIAL_MARKERS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")

STATE: dict = {}
_LOCK = threading.Lock()          # llama.cpp contexts are not thread-safe


def load_model():
    from llama_cpp import Llama

    path = os.environ.get("GGUF_PATH") or hf_hub_download(repo_id=config.HF_REPO_ID,
                                                          filename=config.GGUF_FILENAME)
    log.info("loading %s", path)
    t0 = time.perf_counter()
    llm = Llama(model_path=path, n_ctx=config.N_CTX, n_threads=os.cpu_count(), n_gpu_layers=0,
                verbose=False)
    log.info("model loaded in %.1fs", time.perf_counter() - t0)
    return llm


@asynccontextmanager
async def lifespan(_: FastAPI):
    STATE["llm"] = load_model()           # once, at startup - never inside a request
    yield
    STATE.clear()


app = FastAPI(
    title="Talk Like Elon",
    description=("Answers questions in the style of Elon Musk with our fine-tuned, Q4_K_M-quantized "
                 f"model `{config.HF_REPO_ID}`, running locally on CPU. Answers are AI-generated "
                 "imitations, not real quotes."),
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST", "OPTIONS"],
                   allow_headers=["*"])


class ChatRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"question": "What do you think about Mars?", "max_new_tokens": 128, "temperature": 0.0, "seed": 42}]})

    question: StrictStr = Field(..., min_length=1, max_length=2000,
                                description="The interviewer's question (1-2000 characters, not blank).")
    max_new_tokens: StrictInt = Field(256, ge=1, le=512, description="Maximum tokens to generate (1-512).")
    temperature: float = Field(0.7, ge=0.0, le=1.5, allow_inf_nan=False, strict=True,
                               description="Sampling temperature (0 = greedy, up to 1.5).")
    seed: Optional[StrictInt] = Field(None, description="Optional random seed for reproducible sampling.")

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be empty or whitespace only")
        return v


class ChatResponse(BaseModel):
    answer: str
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    model: str
    base_model: str
    quantization: str


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model=config.HF_REPO_ID, base_model=config.BASE_MODEL,
                          quantization=config.QUANTIZATION)


def build_tokens(llm, question: str) -> list[int]:
    """Template tokens are parsed as special tokens; the user's text never is."""
    clean = question.strip()
    for m in SPECIAL_MARKERS:
        clean = clean.replace(m, "")
    return (llm.tokenize(PROMPT_PREFIX.encode(), add_bos=False, special=True)
            + llm.tokenize(clean.encode(), add_bos=False, special=False)
            + llm.tokenize(PROMPT_SUFFIX.encode(), add_bos=False, special=True))


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    t0 = time.perf_counter()
    llm = STATE["llm"]
    # llama.cpp treats 0xFFFFFFFF as "random", so keep explicit seeds below it.
    seed = req.seed % 0xFFFFFFFF if req.seed is not None else random.randrange(0xFFFFFFFF)
    with _LOCK:
        llm.reset()                        # independent request: no state from earlier questions
        out = llm.create_completion(
            prompt=build_tokens(llm, req.question), max_tokens=req.max_new_tokens,
            temperature=req.temperature, top_p=config.TOP_P, repeat_penalty=config.REPEAT_PENALTY,
            seed=seed, stop=STOP)
    answer = out["choices"][0]["text"].strip()
    return ChatResponse(answer=answer, latency_ms=round((time.perf_counter() - t0) * 1000))


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"service": "Talk Like Elon", "docs": "/docs", "health": "/health", "chat": "POST /chat"}
