"""Settings of the Talk Like Elon service."""

# Our own fine-tuned model, published on Hugging Face (public repository).
HF_REPO_ID = "omareldeeb123/Qwen2.5-3B-Talk-Like-Elon-GGUF"
GGUF_FILENAME = "qwen2.5-3b-talk-like-elon.Q4_K_M.gguf"

# Same system prompt as in training and evaluation (notebook.ipynb).
SYSTEM_PROMPT = (
    "You are an AI imitation of Elon Musk's speaking style, trained on public interview transcripts. "
    "Answer the interviewer's question in the first person, the way Elon Musk talks in interviews: "
    "direct, conversational, thinking from first principles about engineering, technology and the "
    "long-term future. Your answers are AI-generated and are not real quotes."
)

# Reported by GET /health.
BASE_MODEL = "unsloth/Qwen2.5-3B-Instruct"
QUANTIZATION = "Q4_K_M"

# Inference settings (CPU, llama.cpp).
N_CTX = 2048
TOP_P = 0.95
REPEAT_PENALTY = 1.1
