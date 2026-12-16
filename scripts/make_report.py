"""Build report.pdf from the real outputs of the project.

Inputs (all produced by the pipeline, nothing typed by hand except narrative text):
  data/dataset_stats.json, data/elon_qa.json                 dataset (scripts/build_dataset.py)
  results/training_run/*.json, loss_curve.png                 training run + evaluation (scripts/collect_results.py)
  results/eval_completion/*.json                              outputs of eval/eval_completion.ipynb (also on HF)
  results/codespaces/*.json                                   API measurements in GitHub Codespaces
  results/screenshots/*.png                                   UI screenshots
  results/team.json                                           team members and contributions
Run:  python scripts/make_report.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
TR = R / "training_run"
CS = R / "codespaces"
SHOTS = R / "screenshots"

HF_URL = "https://huggingface.co/omareldeeb123/Qwen2.5-3B-Talk-Like-Elon-GGUF"
GH_URL = "https://github.com/omareldeeb123/talk-like-elon"


def load(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


stats = load(ROOT / "data/dataset_stats.json")
pairs = load(ROOT / "data/elon_qa.json")
res = load(TR / "results.json")
per_q = load(R / "eval_completion/eval_per_question.json")
per_q_rp = load(R / "eval_completion/eval_per_question_rp.json")
loss = load(TR / "loss_history.json")
cs = load(CS / "codespaces_results.json", {})
team = load(R / "team.json")
notes = load(R / "report_notes.json", {})

# ------------------------------------------------------------------ styles
ss = getSampleStyleSheet()
BASE = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.6, leading=13.2, spaceAfter=5)
SMALL = ParagraphStyle("s", parent=BASE, fontSize=8.2, leading=10.6, spaceAfter=2)
CELL = ParagraphStyle("c", parent=BASE, fontSize=7.9, leading=9.9, spaceAfter=0)
CELLB = ParagraphStyle("cb", parent=CELL, fontName="Helvetica-Bold")
MONO = ParagraphStyle("m", parent=CELL, fontName="Courier", fontSize=7.4, leading=9.2)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15, spaceBefore=6, spaceAfter=7,
                    textColor=colors.HexColor("#0b3d6e"))
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.2, spaceBefore=7, spaceAfter=4,
                    textColor=colors.HexColor("#0b3d6e"))
TITLE = ParagraphStyle("t", parent=H1, fontSize=24, alignment=TA_CENTER, spaceAfter=6)
SUB = ParagraphStyle("st", parent=BASE, fontSize=11, alignment=TA_CENTER, textColor=colors.HexColor("#333333"))
CAP = ParagraphStyle("cap", parent=SMALL, textColor=colors.HexColor("#555555"), alignment=TA_CENTER, spaceAfter=8)

story: list = []


def P(text, style=BASE):
    story.append(Paragraph(text, style))


def esc(t, n=None):
    t = str(t)
    if n and len(t) > n:
        t = t[:n].rsplit(" ", 1)[0] + " …"
    return escape(t)


def link(url, text=None):
    return f'<link href="{url}" color="#0b5cad"><u>{escape(text or url)}</u></link>'


def table(rows, widths, header=True, style=CELL, zebra=True, mono_cols=()):
    data = []
    for i, r in enumerate(rows):
        data.append([c if not isinstance(c, str) else
                     Paragraph(c, CELLB if (header and i == 0) else (MONO if j in mono_cols else style))
                     for j, c in enumerate(r)])
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c2cc")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3eaf2")))
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f7f9fb")))
    t.setStyle(TableStyle(st))
    story.append(t)
    story.append(Spacer(1, 6))


def img(path, width, caption=None):
    path = Path(path)
    if not path.exists():
        P(f"<b>[missing figure: {escape(str(path.relative_to(ROOT)))}]</b>")
        return
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    story.append(Image(str(path), width=width, height=width * h / w))
    if caption:
        P(caption, CAP)


def f(x, d=2):
    return f"{x:.{d}f}" if isinstance(x, (int, float)) else str(x)


W = A4[0] - 3.6 * cm
S, D, PAIR, AUTO = res["summary"], res["decision"], res["pairwise"], res["auto_metrics"]
TRN, ENV, SIZES, SPEED, CPU = res["train"], res["env"], res["sizes_gib"], res["speed_gpu"], res["speed_cpu_llama_bench"]
SEC = res["secondary"]
GiB = 1024 ** 3

# ------------------------------------------------------------------ title page
story.append(Spacer(1, 3.2 * cm))
P("Talk Like Elon", TITLE)
P("Fine-tuning, quantizing and deploying a small LLM that answers in the style of Elon Musk's interviews", SUB)
story.append(Spacer(1, 0.6 * cm))
P("AI Platforms — Course Project, Fall 2026<br/>Faculty of Computers and Data Science, Alexandria University<br/>"
  "Professor: Dr. Yasser Foad · TA: Ahmed Yousri", SUB)
story.append(Spacer(1, 0.6 * cm))
team_id = team.get("team_id") if team else None
if team_id:
    P(f"<b>Team ID:</b> {escape(team_id)}", SUB)
story.append(Spacer(1, 1.0 * cm))
table([["Deliverable", "Link / value"],
       ["GitHub repository (public)", link(GH_URL)],
       ["Hugging Face model (public)", link(HF_URL)],
       ["Base model", "<font face='Courier'>unsloth/Qwen2.5-3B-Instruct</font>"],
       ["Published file", "<font face='Courier'>qwen2.5-3b-talk-like-elon.Q4_K_M.gguf</font> "
                          f"({res['q4_bytes']:,} bytes = {SIZES['gguf_q4_k_m']:.2f} GiB, sha256 {res['q4_sha256'][:16]}…)"],
       ["Service", "FastAPI on CPU in GitHub Codespaces: <font face='Courier'>uvicorn app.main:app --host 0.0.0.0 --port 8000</font>"]],
      [4.2 * cm, W - 4.2 * cm])
story.append(Spacer(1, 0.6 * cm))
P("All numbers in this report are measured outputs of the project: the dataset statistics come from "
  "<font face='Courier'>data/dataset_stats.json</font>, training and evaluation numbers from the executed "
  "<font face='Courier'>notebook.ipynb</font> and <font face='Courier'>eval/eval_completion.ipynb</font> (their outputs are also published in "
  "<font face='Courier'>training_run/</font> on Hugging Face), "
  "and deployment numbers from requests to the running service in GitHub Codespaces. "
  "Every model answer shown is an <b>AI-generated imitation, not a real quote</b>.", SMALL)
story.append(PageBreak())

# ------------------------------------------------------------------ 1. dataset
P("1. Dataset", H1)
P("1.1 Source and collection", H2)
P(f"Source: the English interview transcripts of {link('https://elon-musk-interviews.com', 'elon-musk-interviews.com')}. "
  "The site is a WordPress.com blog, so instead of scraping rendered pages we downloaded the posts through its public "
  "WordPress REST API, which returns the same HTML the site shows (one request per 100 posts, cached locally). "
  f"The <i>english</i> category has <b>{stats['english_posts']}</b> posts: podcasts (Joe Rogan, Lex Fridman), TV and "
  "conference interviews (TED, Bill Maher, WSJ, CodeCon, World Government Summit), company events with audience Q&amp;A "
  "and a few presentations. Several long interviews are published both in parts and again as an \"all-in-one\" post; "
  f"we grouped these into <b>{stats['interview_groups']}</b> interview groups. Code: "
  "<font face='Courier'>scripts/build_dataset.py</font> (fully reproducible).")
P("1.2 Transcript format and pair construction", H2)
P("We inspected the HTML before writing the parser. Each speaker turn is a paragraph that starts with a bold label, "
  "<font face='Courier'>&lt;strong&gt;Joe Rogan:&lt;/strong&gt;</font>; long answers continue in unlabeled paragraphs. "
  "The parser (1) splits every post into turns, appending unlabeled paragraphs to the current speaker; (2) normalizes "
  "labels and typos (<i>Elon</i>, <i>Eon Musk</i> → Elon Musk; <i>Lex Friman</i> → Lex Fridman; colons inside or outside "
  "the bold tag); (3) classifies every speaker as <b>Elon</b>, <b>interviewer</b> (hosts, moderators, audience members) "
  "or <b>other</b> — co-guests and colleagues who are not interviewers (Kimbal and Maye Musk, Drew Baglino, Tesla and "
  "Neuralink engineers, Rogan's producer Jamie, unattributable <i>Crosstalk</i>); (4) pairs each interviewer turn with "
  "the Elon turn that follows it. When the interviewer only interjects a short backchannel (≤5 words, no question mark, "
  "e.g. \"Right.\") in the middle of Elon's answer, the interjection is removed and the two Elon parts are merged into "
  "one answer.")
P("1.3 Cleaning and filtering", H2)
P("Removed from the text: timestamps such as (12:34), translator notes and stage directions that the site sets in "
  "italics or brackets ((laughs), (applause), (Elon enters the stage), glossary insertions), editorial intro/outro "
  "paragraphs, and typographic quotes (normalized to ASCII). Pairs were excluded when the answer had fewer than 8 words, "
  "when the question had fewer than 3 words or was a context-dependent follow-up (\"Why?\", \"Like what?\"), when the "
  "\"question\" was a short remark without a question mark (fewer than 8 words), and when the previous turn came from a "
  "non-interviewer. Answers longer than 300 words were cut at a sentence boundary (flag "
  "<font face='Courier'>answer_truncated</font>); one very long question was trimmed to its last 1,500 characters. "
  "Duplicates were removed by exact match of the normalized answer and by near-duplicate detection (6-gram Jaccard ≥ 0.6). "
  "We then read a seeded sample of 36 pairs from 12 different interviews and fixed the systematic problems we found "
  "(staff answering in audience Q&amp;A sessions were being treated as interviewers; spacing artifacts around italic titles).")
ex = stats["excluded"]
rows = [["Step / reason", "Pairs"], ["Candidate pairs after speaker filtering (before dedup)", str(stats["raw_pairs_before_dedup"])]]
labels = {"duplicate_exact": "removed: exact duplicate (mostly all-in-one re-posts)", "duplicate_near": "removed: near duplicate",
          "answer_too_short": "excluded before pairing: answer < 8 words", "question_from_non_interviewer":
          "excluded: reply to a co-guest / staff member (ambiguous)", "short_non_question_remark":
          "excluded: short remark, not a question", "question_too_short": "excluded: question < 3 words",
          "context_dependent_followup": "excluded: context-dependent follow-up", "question_is_backchannel":
          "excluded: backchannel as question"}
for k in ["duplicate_exact", "duplicate_near"]:
    rows.append([labels[k], f"−{ex.get(k, 0)}"])
rows.append(["<b>Final dataset</b>", f"<b>{stats['final_pairs']}</b>"])
for k in ["answer_too_short", "question_from_non_interviewer", "short_non_question_remark", "question_too_short",
          "context_dependent_followup", "question_is_backchannel"]:
    rows.append([labels[k], str(ex.get(k, 0))])
table(rows, [W - 3 * cm, 3 * cm])
P("1.4 Counts and split", H2)
sc = stats["split_counts"]
P(f"The final file <font face='Courier'>data/elon_qa.json</font> has <b>{stats['final_pairs']}</b> pairs: "
  f"<b>{sc['train']}</b> for training and <b>{sc['eval']}</b> held out for evaluation. The split is by <b>interview</b> "
  f"(seed {stats['seed']}): whole interviews go to one side, so no answer, topic thread or interviewer turn of an evaluation "
  "interview is seen in training, and the largest podcasts (over 8 % of the data each) stay in training. We verified that "
  f"no normalized question or answer appears in both splits ({len(stats['cross_split_exact_duplicates'])} found). "
  f"Answers average {stats['answer_words']['mean']} words (min {stats['answer_words']['min']}, max {stats['answer_words']['max']}); "
  f"questions average {stats['question_words']['mean']} words. Every record keeps its "
  "<font face='Courier'>source_url</font>, <font face='Courier'>interview_id</font>, interviewer name and publication date.")
ppi = stats["pairs_per_interview"]
ev = set(stats["eval_interviews"])
items = sorted(ppi.items(), key=lambda kv: -kv[1])
half = (len(items) + 1) // 2
rows = [["Interview group", "Pairs", "Split", "Interview group", "Pairs", "Split"]]
for i in range(half):
    a = items[i]
    b = items[i + half] if i + half < len(items) else ("", "")
    rows.append([esc(a[0]), str(a[1]), "eval" if a[0] in ev else "train",
                 esc(b[0]), str(b[1]) if b[1] != "" else "", ("eval" if b[0] in ev else "train") if b[0] else ""])
table(rows, [5.3 * cm, 1.1 * cm, 1.1 * cm, 5.3 * cm, 1.1 * cm, 1.1 * cm])
P("<b>Is it enough?</b> About 1,000 training pairs (≈80k answer words) is small for teaching new knowledge but is in the "
  "range commonly used to adapt the <i>tone and format</i> of an instruction-tuned model with LoRA, which is the goal "
  "here. Limits: one speaker; the material is dominated by a few long podcasts (Joe Rogan #1169 and #1470 and Lex Fridman "
  "give 47 % of the pairs), it covers 2013–2023 only, and spoken answers were transcribed and lightly edited by the site's "
  "author (some passages are translations back to English).", BASE)
P("1.5 Examples", H2)
rng = random.Random(7)
train_ex = [p for p in pairs if p["split"] == "train" and 25 < len(p["answer"].split()) < 70]
eval_ex = [p for p in pairs if p["split"] == "eval" and 20 < len(p["answer"].split()) < 70]
rows = [["Split / source", "Question (interviewer)", "Answer (Elon Musk)"]]
for p in rng.sample(train_ex, 3) + rng.sample(eval_ex, 1):
    rows.append([f"{p['split']}<br/>{esc(p['source_title'], 40)}<br/>({esc(p['interviewer'])})",
                 esc(p["question"], 260), esc(p["answer"], 420)])
table(rows, [3.4 * cm, 5.0 * cm, W - 8.4 * cm])

# ------------------------------------------------------------------ 2. base model
story.append(PageBreak())
P("2. Base model", H1)
P("We chose <b>unsloth/Qwen2.5-3B-Instruct</b> (3.09 B parameters, Qwen2.5 instruction-tuned, ChatML template). The "
  "decision followed the hard constraints of the project:")
table([["Constraint", "How Qwen2.5-3B-Instruct meets it"],
       ["1–4 B parameters, instruction-tuned", "3.09 B parameters (inside the range with margin), released as an Instruct model."],
       ["Unsloth LoRA on a free GPU", "Officially supported by Unsloth; a 16-bit LoRA with gradient checkpointing fits a 15 GB T4 "
        f"(peak reserved VRAM in our run is printed in the notebook)."],
       ["Quantized CPU inference in Codespaces", "Supported by llama.cpp; Q4_K_M is about 1.8–1.9 GiB, so it loads in the "
        "8 GB RAM of a 2–4 core Codespace and generates several tokens per second on CPU."],
       ["Public release of a fine-tune", "The Qwen research licence of the 3B model allows non-commercial use and "
        "redistribution of derivatives with the licence and attribution (\"Built with Qwen\"), which fits a public "
        "course project; the model card states this."],
       ["Persona use", "The licence has no clause against imitating a person's speaking style; we still label every answer "
        "as an AI imitation (Section 9)."]],
      [4.2 * cm, W - 4.2 * cm])
P("<b>Alternatives considered (not trained).</b> <i>Llama-3.2-3B-Instruct</i> (the example in the brief) was the closest "
  "alternative, but its acceptable-use policy forbids impersonating an individual without consent and requires "
  "\"Llama\" at the start of a derivative's name — a first-person Elon Musk persona is a poor fit for that policy. "
  "<i>Qwen3-4B-Instruct-2507</i> has 4.02 B parameters, at the upper edge of the allowed range, and its roughly 30 % more "
  "parameters mean proportionally slower CPU inference. <i>Llama-3.2-1B / Qwen2.5-1.5B</i> would be faster on CPU but noticeably weaker at coherent long answers. "
  "Because each training + evaluation run takes roughly two hours of the free GPU quota, we trained only the chosen model "
  "and do not report measured comparisons between base models.")

# ------------------------------------------------------------------ 3. fine-tuning
P("3. Fine-tuning", H1)
hp = TRN["hyperparameters"]
lora = TRN["lora"]
table([["Setting", "Value"],
       ["Framework", f"Unsloth {ENV['unsloth']}, TRL {ENV['trl']}, transformers {ENV['transformers']}, PEFT {ENV['peft']}, "
                     f"PyTorch {ENV['torch']} (CUDA {ENV['cuda']}), Python {ENV['python']}"],
       ["GPU", f"{ENV['gpu']} ({ENV['gpu_vram_gb']} GB) on free Google Colab, {ENV['cpu_count']} CPU cores"],
       ["Base weights", "16-bit (fp16; T4 has no bf16) — a 16-bit LoRA, not 4-bit QLoRA, so the \"before quantization\" "
                        "model is truly unquantized"],
       ["LoRA", f"rank r={lora['r']}, alpha={lora['lora_alpha']}, dropout={lora['lora_dropout']}, bias=none, targets "
                f"{', '.join(lora['target_modules'])}; ≈29.9 M trainable parameters (0.96 %)"],
       ["Objective", "causal-LM cross-entropy on the assistant (Elon) tokens only (<font face='Courier'>train_on_responses_only</font>)"],
       ["Optimizer / LR", f"{hp['optim']}, learning rate {hp['learning_rate']}, {hp['lr_scheduler_type']} decay, warm-up "
                          f"{int(hp['warmup_ratio'] * 100)} %, weight decay {hp['weight_decay']}"],
       ["Batch", f"{hp['per_device_train_batch_size']} × gradient accumulation {hp['gradient_accumulation_steps']} = "
                 f"{hp['per_device_train_batch_size'] * hp['gradient_accumulation_steps']} sequences per step, max length "
                 f"{hp['max_seq_len']} tokens, no packing"],
       ["Epochs / steps", f"{hp['num_train_epochs']} epochs = <b>{TRN['steps']} optimizer steps</b> over {TRN['train_examples']} pairs"],
       ["Seed", str(ENV["seed"])],
       ["Training time", f"<b>{TRN['train_minutes']:.1f} min</b> (trainer.train only)"],
       ["Loss", f"training loss {loss['train'][0][1]:.3f} (step 1) → {TRN['final_train_loss']:.3f} (last step); held-out "
                f"loss {loss['eval'][0][1]:.3f} (step {loss['eval'][0][0]}) → {TRN['final_eval_loss']:.3f} (step {loss['eval'][-1][0]})"]],
      [3.4 * cm, W - 3.4 * cm])
P("<b>Chat template.</b> Training, every evaluation run and the API use the model's own ChatML template with the same "
  "system prompt (<font face='Courier'>SYSTEM_PROMPT</font> in <font face='Courier'>app/config.py</font>). One training "
  "example is rendered as:")
sp = TRN["system_prompt"]
table([[f"&lt;|im_start|&gt;system<br/>{esc(sp)}&lt;|im_end|&gt;<br/>&lt;|im_start|&gt;user<br/>"
        "{interviewer question}&lt;|im_end|&gt;<br/>&lt;|im_start|&gt;assistant<br/>{Elon's answer}&lt;|im_end|&gt;"]],
      [W], header=False, mono_cols=(0,), zebra=False)
img(TR / "loss_curve.png", W * 0.86,
    "Figure 1 — Training loss per step (thin), 5-step mean (thick) and loss on the held-out interviews every 10 steps. "
    "The held-out set was used only for this curve, never for training or checkpoint selection.")
if notes.get("loss"):
    P(notes["loss"])

# ------------------------------------------------------------------ 4. evaluation
story.append(PageBreak())
P("4. Evaluation", H1)
P("4.1 Method and why", H2)
P("The method was written down in <font face='Courier'>eval/EVAL_PLAN.md</font> and committed to the repository "
  "<b>before</b> any model output existed, including the decision rules. All systems answer the same "
  f"<b>{len(per_q)}</b> held-out questions (7 whole interviews never seen in training) with the same system prompt, the "
  "same chat template and greedy decoding (temperature 0, max 256 new tokens, no repetition penalty). We measure two "
  "things separately:")
P("• <b>Answer quality</b> (independent of voice): an LLM judge from a different model family "
  "(Llama-3.1-8B-Instruct, Q4_K_M GGUF on llama.cpp) scores relevance, coherence, specificity and absence of repetition from 1 to 5; we also "
  "report the embedding cosine similarity (all-MiniLM-L6-v2) and ROUGE-L between the generated answer and Elon's real "
  "answer to the same question.<br/>"
  "• <b>Resemblance to the interview style</b>: the judge sees Elon's real answer as a style reference and scores from 1 to "
  "5 how much the candidate sounds like him speaking (it is told to ignore factual agreement); a blind pairwise "
  "comparison is run in both A/B orders to cancel position bias; and a transparent stylometric distance compares answer "
  "length, Markdown use, assistant phrases (\"Great question\", \"Here are\"), first-person rate and spoken discourse "
  "markers (\"I mean\", \"you know\", \"I think\") with the real held-out answers.")
P("Judge scores are the expected value of the judge's next-token probabilities over the digits 1–5 (G-Eval style), which "
  "is deterministic and avoids parsing failures. Why this design: no human ratings were available to us at the needed "
  "scale, an 8B open judge can be run inside the notebook on the free GPU, and combining it with reference similarity and "
  "simple countable style features lets each signal cross-check the others. Calibration: the real held-out Elon answers "
  f"receive a mean judge quality score of <b>{S['real_elon_judge_quality']:.2f}</b>.")
REP = res["judge_reproducibility"]
P("<b>How the evaluation was run.</b> The training notebook (<font face='Courier'>notebook.ipynb</font>) generated every "
  "answer and scored all systems. The judge first ran with transformers + bitsandbytes, which needed about 3.5 h on the T4, so "
  "the same judge model, prompts and scoring were moved to llama.cpp (Q4_K_M GGUF); the notebook keeps both outputs. "
  "Colab's free GPU quota then ran out during the pairwise comparisons. Because all answers had been uploaded to Hugging Face, "
  "<font face='Courier'>eval/eval_completion.ipynb</font> finished the evaluation on a new free T4 without regenerating "
  "anything: it re-scored the saved answers (largest difference from the training run's means: "
  f"<b>{max(abs(v['training_run'] - v['this_run']) for v in REP.values()):.3f}</b>), then ran the pairwise comparisons, "
  "bootstrap intervals and decision rules reported below.")
P("4.2 Results: base model vs fine-tuned model (before quantization)", H2)


def row(name, k):
    return [name] + [f(S[k][m], 3) if isinstance(S[k][m], float) else str(S[k][m]) for m in
                     ["judge_quality", "judge_style", "embed_cos_to_real", "rougeL_f1", "style_distance", "words",
                      "markdown", "spoken_markers_per_100w", "assistant_phrases_per_100w"]]


hdr = ["System", "Judge quality (1–5)", "Judge style (1–5)", "Cosine to real", "ROUGE-L", "Style distance ↓",
       "Words", "Markdown share", "Spoken markers /100w", "Assistant phrases /100w"]
re_ = AUTO["real_elon"]
table([hdr, row("Base (original)", "base"), row("Fine-tuned 16-bit", "ft"), row("Fine-tuned Q4_K_M", "q4"),
       ["Real Elon answers", f(S["real_elon_judge_quality"], 3), "—", "1", "1", "0", f(re_["words"], 1),
        f(re_["markdown"], 3), f(re_["spoken_markers_per_100w"], 3), f(re_["assistant_phrases_per_100w"], 3)]],
      [2.6 * cm] + [(W - 2.6 * cm) / 9] * 9)
pb = PAIR["ft_over_base_style"]
pq = PAIR["ft_over_base_quality"]
table([["Comparison (pre-registered rule)", "Measured", "Rule met?"],
       ["Judge style: fine-tuned − base (95 % paired bootstrap CI)",
        f"{D['ft_minus_base_style']['mean']:+.3f} [{D['ft_minus_base_style']['ci95'][0]:+.3f}, {D['ft_minus_base_style']['ci95'][1]:+.3f}]", ""],
       ["Pairwise style: P(fine-tuned preferred), both orders averaged",
        f"{pb['mean_prob']:.3f} (wins {pb['win_rate'] * 100:.0f} %; order A/B {pb['first_order_mean']:.2f} / swapped {pb['swapped_order_mean']:.2f})", ""],
       ["Stylometric distance fine-tuned < base", f"{S['ft']['style_distance']:.3f} vs {S['base']['style_distance']:.3f}", ""],
       ["<b>Fine-tuning improves style</b> (all three above)", "", "<b>yes</b>" if D["rule_ft_improves_style"] else "<b>no</b>"],
       ["Judge quality: fine-tuned − base (95 % CI); rule: lower bound > −0.30",
        f"{D['ft_minus_base_quality']['mean']:+.3f} [{D['ft_minus_base_quality']['ci95'][0]:+.3f}, {D['ft_minus_base_quality']['ci95'][1]:+.3f}]",
        "<b>yes</b>" if D["rule_ft_keeps_quality"] else "<b>no</b>"],
       ["Pairwise quality: P(fine-tuned preferred)", f"{pq['mean_prob']:.3f} (wins {pq['win_rate'] * 100:.0f} %)", ""]],
      [7.6 * cm, W - 9.4 * cm, 1.8 * cm])
if notes.get("eval_summary"):
    P(notes["eval_summary"])
P("4.3 Side-by-side answers on the same held-out questions", H2)
show = notes.get("side_by_side_ids") or [q["id"] for q in per_q[:3]]
for qid in show:
    q = next(x for x in per_q if x["id"] == qid)
    story.append(KeepTogether([
        Paragraph(f"<b>Q</b> ({esc(qid)}): {esc(q['question'], 330)}", SMALL),
        Table([[Paragraph(h, CELLB) for h in ["Real Elon answer", "Base model", "Fine-tuned (16-bit)"]],
               [Paragraph(esc(q["real_answer"], 520), CELL), Paragraph(esc(q["base_answer"], 520), CELL),
                Paragraph(esc(q["ft_answer"], 520), CELL)],
               [Paragraph("", CELL), Paragraph(f"quality {q['base_judge_quality']:.2f} · style {q['base_judge_style']:.2f}", CELL),
                Paragraph(f"quality {q['ft_judge_quality']:.2f} · style {q['ft_judge_style']:.2f}", CELL)]],
              colWidths=[W / 3] * 3, style=TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c2cc")),
                                                       ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                                       ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3eaf2"))])),
        Spacer(1, 7)]))
P("4.4 Failure cases", H2)
for qid, comment in notes.get("failures", []):
    q = next(x for x in per_q if x["id"] == qid)
    story.append(KeepTogether([
        Paragraph(f"<b>Q</b> ({esc(qid)}): {esc(q['question'], 260)}", SMALL),
        Paragraph(f"<b>Fine-tuned answer</b> (judge quality {q['ft_judge_quality']:.2f}): {esc(q['ft_answer'], 600)}", SMALL),
        Paragraph(f"<i>What goes wrong:</i> {comment}", SMALL), Spacer(1, 6)]))

P("4.5 Secondary, post-hoc: the decoding setting of the deployed API", H2)
SS, SD, SP = SEC["summary"], SEC["decision"], SEC["pairwise"]
P("<b>Not pre-registered.</b> Because most greedy fine-tuned answers loop, we added one comparison after seeing the "
  "primary results: all three systems answer the same 176 questions with the setting the API uses "
  "(<font face='Courier'>repeat_penalty 1.1</font> over the last 64 tokens, temperature 0, 256 new tokens; llama.cpp for all "
  "three, the fine-tuned model as an unquantized F16 GGUF). Scoring is unchanged. These numbers describe the deployed "
  "service better, but they do not replace the pre-registered result above.")
rows = [["System (repeat_penalty 1.1)", "Judge quality", "Judge style", "Cosine to real", "Style distance ↓", "Words",
         "Repetitive answers", "Hit 256-token limit"]]
for k, name in [("base", "Base (F16)"), ("ft", "Fine-tuned (F16)"), ("q4", "Fine-tuned Q4_K_M")]:
    rows.append([name, f(SS[k]["judge_quality"], 3), f(SS[k]["judge_style"], 3), f(SS[k]["embed_cos_to_real"], 3),
                 f(SS[k]["style_distance"], 3), f(SS[k]["words"], 1), str(SS[k]["repetitive_answers(4gram_rep>0.3)"]),
                 str(SS[k]["hit_256_token_limit"])])
table(rows, [3.4 * cm] + [(W - 3.4 * cm) / 7] * 7)
table([["Comparison (same rules as above)", "Measured", "Rule met?"],
       ["Judge style: fine-tuned − base (95 % CI)",
        f"{SD['ft_minus_base_style']['mean']:+.3f} [{SD['ft_minus_base_style']['ci95'][0]:+.3f}, {SD['ft_minus_base_style']['ci95'][1]:+.3f}]", ""],
       ["Pairwise style: P(fine-tuned preferred)", f"{SP['ft_over_base_style']['mean_prob']:.3f} (wins {SP['ft_over_base_style']['win_rate'] * 100:.0f} %)", ""],
       ["Stylometric distance fine-tuned < base", f"{SS['ft']['style_distance']:.3f} vs {SS['base']['style_distance']:.3f}", ""],
       ["<b>Fine-tuning improves style</b>", "", "<b>yes</b>" if SD["rule_ft_improves_style"] else "<b>no</b>"],
       ["Judge quality: fine-tuned − base (95 % CI)",
        f"{SD['ft_minus_base_quality']['mean']:+.3f} [{SD['ft_minus_base_quality']['ci95'][0]:+.3f}, {SD['ft_minus_base_quality']['ci95'][1]:+.3f}]",
        "<b>yes</b>" if SD["rule_ft_keeps_quality"] else "<b>no</b>"],
       ["Q4_K_M − fine-tuned F16: quality / style",
        f"{SD['q4_minus_ft_quality']['mean']:+.3f} [{SD['q4_minus_ft_quality']['ci95'][0]:+.3f}, {SD['q4_minus_ft_quality']['ci95'][1]:+.3f}] / "
        f"{SD['q4_minus_ft_style']['mean']:+.3f} [{SD['q4_minus_ft_style']['ci95'][0]:+.3f}, {SD['q4_minus_ft_style']['ci95'][1]:+.3f}]",
        "<b>yes</b>" if SD["rule_q4_acceptable"] else "<b>no</b>"]],
      [7.6 * cm, W - 9.4 * cm, 1.8 * cm])
P(f"The repetition penalty removes almost all loops (fine-tuned: {SS['ft']['repetitive_answers(4gram_rep>0.3)']} of 176) and "
  f"the fine-tuned judge scores rise (quality {S['ft']['judge_quality']:.2f} → {SS['ft']['judge_quality']:.2f}, "
  f"+{SS['ft']['judge_quality'] - S['ft']['judge_quality']:.2f}; style {S['ft']['judge_style']:.2f} → {SS['ft']['judge_style']:.2f}, "
  f"+{SS['ft']['judge_style'] - S['ft']['judge_style']:.2f}). The fine-tuned model is now the closer one by the "
  f"transparent style features (distance {SS['ft']['style_distance']:.3f} vs {SS['base']['style_distance']:.3f}: no assistant "
  "phrases and a first-person rate close to the real answers), and it answers in about half as many words as Elon "
  f"({SS['ft']['words']:.0f} vs {AUTO['real_elon']['words']:.0f}) — the base model writes long, polished answers that start "
  "with 'Hey there!' or 'Absolutely!'. The judge, however, still prefers the base model on both quality and style, so the "
  "pre-registered style rule is still not met. Our reading: the fine-tune learned the surface of spoken interview answers "
  "(short, hedged, conversational) more than Elon's content and confidence, and the 8B judge rewards complete, well-organised "
  "answers. Quantization remains harmless under this setting as well.")
for qid in notes.get("secondary_side_by_side_ids", []):
    q = next(x for x in per_q_rp if x["id"] == qid)
    story.append(KeepTogether([
        Paragraph(f"<b>Q</b> ({esc(qid)}): {esc(q['question'], 330)}", SMALL),
        Table([[Paragraph(h, CELLB) for h in ["Real Elon answer", "Base model (rp 1.1)", "Fine-tuned Q4_K_M (rp 1.1, as deployed)"]],
               [Paragraph(esc(q["real_answer"], 480), CELL), Paragraph(esc(q["base_answer"], 480), CELL),
                Paragraph(esc(q["q4_answer"], 480), CELL)],
               [Paragraph("", CELL), Paragraph(f"quality {q['base_judge_quality']:.2f} · style {q['base_judge_style']:.2f}", CELL),
                Paragraph(f"quality {q['q4_judge_quality']:.2f} · style {q['q4_judge_style']:.2f}", CELL)]],
              colWidths=[W / 3] * 3, style=TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c2cc")),
                                                       ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                                       ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3eaf2"))])),
        Spacer(1, 7)]))
P("<b>Failure cases that remain with the repetition penalty:</b>", BASE)
for qid, comment in notes.get("secondary_failures", []):
    q = next(x for x in per_q_rp if x["id"] == qid)
    story.append(KeepTogether([
        Paragraph(f"<b>Q</b> ({esc(qid)}): {esc(q['question'], 260)}", SMALL),
        Paragraph(f"<b>Fine-tuned answer</b> (judge quality {q['ft_judge_quality']:.2f}): {esc(q['ft_answer'], 600)}", SMALL),
        Paragraph(f"<i>What goes wrong:</i> {comment}", SMALL), Spacer(1, 6)]))

# ------------------------------------------------------------------ 5. quantization
story.append(PageBreak())
P("5. Quantization: before and after Q4_K_M", H1)
P(f"Export path: LoRA merged into the 16-bit base weights (Unsloth <font face='Courier'>save_pretrained_merged</font>) → "
  f"GGUF F16 with llama.cpp <font face='Courier'>convert_hf_to_gguf.py</font> → <font face='Courier'>llama-quantize … Q4_K_M</font> "
  f"(llama.cpp commit <font face='Courier'>{ENV['llama_cpp_commit'][:10]}</font>).")
P("5.1 Size on disk of the exact artifacts (GiB = 1024³ bytes)", H2)
table([["Artifact", "Precision", "Size", "vs merged 16-bit"],
       ["LoRA adapter directory (adapter + tokenizer files)", "fp16 / fp32 adapter", f"{SIZES['lora_adapter_dir'] * 1024:.0f} MiB", "—"],
       ["Merged model, safetensors shards", "16-bit (fp16)", f"{SIZES['merged_16bit_safetensors']:.2f} GiB", "100 %"],
       ["GGUF F16", "16-bit", f"{SIZES['gguf_f16']:.2f} GiB", f"{100 * SIZES['gguf_f16'] / SIZES['merged_16bit_safetensors']:.0f} %"],
       ["<b>GGUF Q4_K_M (published)</b>", "4-bit k-quants (mixed 4/6-bit)", f"<b>{SIZES['gguf_q4_k_m']:.2f} GiB</b>",
        f"<b>{100 * SIZES['gguf_q4_k_m'] / SIZES['merged_16bit_safetensors']:.0f} %</b> (−{100 * D['q4_size_reduction']:.0f} %)"]],
      [6.4 * cm, 3.6 * cm, 2.6 * cm, W - 12.6 * cm])
P("5.2 Answer quality before vs after", H2)
pq4s, pq4q = PAIR["q4_over_ft_style"], PAIR["q4_over_ft_quality"]
table([["Measure", "Fine-tuned 16-bit", "Fine-tuned Q4_K_M", "Difference (95 % CI)"],
       ["Judge quality (1–5)", f(S["ft"]["judge_quality"], 3), f(S["q4"]["judge_quality"], 3),
        f"{D['q4_minus_ft_quality']['mean']:+.3f} [{D['q4_minus_ft_quality']['ci95'][0]:+.3f}, {D['q4_minus_ft_quality']['ci95'][1]:+.3f}]"],
       ["Judge style (1–5)", f(S["ft"]["judge_style"], 3), f(S["q4"]["judge_style"], 3),
        f"{D['q4_minus_ft_style']['mean']:+.3f} [{D['q4_minus_ft_style']['ci95'][0]:+.3f}, {D['q4_minus_ft_style']['ci95'][1]:+.3f}]"],
       ["Cosine to real answer", f(S["ft"]["embed_cos_to_real"], 3), f(S["q4"]["embed_cos_to_real"], 3), ""],
       ["Stylometric distance ↓", f(S["ft"]["style_distance"], 3), f(S["q4"]["style_distance"], 3), ""],
       ["Pairwise: P(Q4_K_M preferred) style / quality", "", "", f"{pq4s['mean_prob']:.3f} / {pq4q['mean_prob']:.3f}"],
       ["Cosine between the two systems' answers", "", "", f"{AUTO['ft_vs_q4_embed_cos']:.3f}"],
       ["Same first 20 words (greedy)", "", "", f"{100 * AUTO['ft_vs_q4_identical_first_20_words']:.0f} % of questions"],
       ["Control: F16 GGUF vs 16-bit HF, same first 20 words", "", "",
        f"{100 * AUTO['f16gguf_vs_ft_identical_first_20_words(subset)']:.0f} % (first {res['f16_subset']} questions)"],
       ["Control: Q4_K_M answers regenerated with llama.cpp b13171, same first 20 words", "", "",
        f"{100 * SEC['controls']['q4_this_build_vs_training_run_identical_first_20_words(40)']:.0f} % (40 questions)"],
       ["Control: F16 GGUF rebuilt from the LoRA adapter, same first 20 words", "", "",
        f"{100 * SEC['controls']['rebuilt_ft_f16_vs_training_run_f16_identical_first_20_words']:.1f} % (40 questions)"],
       ["<b>Pre-registered rule: Q4_K_M acceptable</b>", "", "", "<b>yes</b>" if D["rule_q4_acceptable"] else "<b>no</b>"]],
      [5.6 * cm, 2.6 * cm, 2.6 * cm, W - 10.8 * cm])
if notes.get("quant"):
    P(notes["quant"])
P("5.3 Speed", H2)
hf, g4, g16 = SPEED["hf_ft_fp16_gpu"], SPEED["gguf_q4_gpu"], SPEED["gguf_f16_gpu"]
c16, c4 = CPU.get("gguf_f16_cpu", {}), CPU.get("gguf_q4_cpu", {})
rows = [["Runtime / hardware", "Model", "Prompts", "New tokens", "Decode tokens/s", "Notes"],
        [f"transformers, {ENV['gpu']}, batch 1", "16-bit merged weights (pre-quant)", str(hf["prompts"]), str(hf["new_tokens"]),
         f(hf["tokens_per_s"], 1), "wall time incl. prompt; unfused PyTorch kernels"],
        [f"llama.cpp, {ENV['gpu']}, all layers offloaded", "GGUF F16", str(g16["prompts"]), str(g16["new_tokens"]),
         f(g16["decode_tps_mean"], 1), f"prompt {f(g16['prompt_tps_mean'], 0)} tok/s"],
        [f"llama.cpp, {ENV['gpu']}, all layers offloaded", "<b>GGUF Q4_K_M</b>", str(g4["prompts"]), str(g4["new_tokens"]),
         f"<b>{f(g4['decode_tps_mean'], 1)}</b>", f"prompt {f(g4['prompt_tps_mean'], 0)} tok/s"],
        [f"llama-bench, Colab CPU ({CPU.get('threads')} threads)", "GGUF F16", "pp128 / tg64", "64",
         f(c16.get("decode_64_tps", "n/a"), 2), f"prompt {f(c16.get('prompt_128_tps', 'n/a'), 1)} tok/s"],
        [f"llama-bench, Colab CPU ({CPU.get('threads')} threads)", "<b>GGUF Q4_K_M</b>", "pp128 / tg64", "64",
         f"<b>{f(c4.get('decode_64_tps', 'n/a'), 2)}</b>", f"prompt {f(c4.get('prompt_128_tps', 'n/a'), 1)} tok/s"]]
for k in ["bench_q4", "bench_f16"]:
    b = cs.get(k)
    if b:
        rows.append([f"llama-bench, Codespaces CPU ({b['threads']} threads)", "GGUF " + ("Q4_K_M" if k == "bench_q4" else "F16"),
                     "pp128 / tg64", "64", f(b["decode_64_tps"], 2), f"prompt {f(b['prompt_128_tps'], 1)} tok/s"])
table(rows, [4.6 * cm, 3.2 * cm, 1.6 * cm, 1.5 * cm, 1.8 * cm, W - 12.7 * cm])
P(f"Same-hardware comparisons are the two llama.cpp rows on the T4 and the two llama-bench rows on the same CPU, which "
  f"differ only in quantization. The transformers row uses a different runtime, so its gap to llama.cpp is not caused "
  f"by quantization alone. CPU model: {escape(str(CPU.get('cpu', '')))}.")
if notes.get("speed"):
    P(notes["speed"])

# ------------------------------------------------------------------ 6. deployment
story.append(PageBreak())
P("6. Deployment", H1)
P(f"<b>Hugging Face (public):</b> {link(HF_URL)} — file <font face='Courier'>qwen2.5-3b-talk-like-elon.Q4_K_M.gguf</font>, "
  "uploaded directly from the Colab notebook (its section 14), together with the training/evaluation outputs in "
  "<font face='Courier'>training_run/</font>. The GGUF is not in the GitHub repository or its history; the service "
  "downloads it with <font face='Courier'>hf_hub_download</font>.")
P("<b>Service</b> (<font face='Courier'>app/main.py</font>, <font face='Courier'>app/config.py</font>): FastAPI + "
  "llama-cpp-python. The model is downloaded and loaded <b>once</b> in the FastAPI lifespan handler at startup; each "
  "<font face='Courier'>POST /chat</font> builds a fresh prompt (system prompt + one user turn, no history), resets the "
  "llama.cpp context, generates on CPU, and returns <font face='Courier'>answer</font> and the measured "
  "<font face='Courier'>latency_ms</font>. Pydantic strict types enforce the contract (question 1–2000 characters, not "
  "blank; max_new_tokens 1–512, default 256; temperature 0–1.5, default 0.7, 0.0 kept as greedy; optional integer seed "
  "passed to the sampler); violations return HTTP 422. CORS is enabled for the browser UI. Special tokens typed by a user "
  "are stripped so a question cannot inject a new system turn.")
P("<b>Codespaces setup</b> (<font face='Courier'>.devcontainer/devcontainer.json</font>): image "
  "<font face='Courier'>mcr.microsoft.com/devcontainers/python:3.11-bookworm</font>, 4 CPU / 8 GB host requirement, "
  "<font face='Courier'>postCreateCommand</font> installs <font face='Courier'>requirements.txt</font> (llama-cpp-python is "
  "compiled for the Codespace CPU) and pre-downloads the GGUF; port 8000 is forwarded and was set to <b>public</b> (GitHub resets "
  "the visibility to private when a Codespace restarts, so it is set again after each restart). Start "
  "command from the repository root: <font face='Courier'>uvicorn app.main:app --host 0.0.0.0 --port 8000</font>.")
if cs:
    P(f"Measured in a fresh Codespace ({escape(cs.get('machine', ''))}); setup: {escape(cs.get('setup_note', ''))}", BASE)
    P("6.1 Two example requests and their actual responses", H2)
    P("The host name in the URLs below is the Codespace these measurements were taken in. A Codespace gets a new public "
      "URL when it is recreated; the current one is the single setting in <font face='Courier'>ui/config.js</font>.", SMALL)
    for ex_ in cs.get("examples", [])[:2]:
        table([["Request (POST " + escape(cs.get("public_url", "")) + "/chat)", "Response (HTTP 200)"],
               [esc(json.dumps(ex_["request"], ensure_ascii=False)), esc(json.dumps(ex_["response"], ensure_ascii=False))]],
              [W * 0.36, W * 0.64], mono_cols=(0, 1))
    hl = cs.get("health")
    if hl:
        P(f"<font face='Courier'>GET /health</font> → <font face='Courier'>{esc(json.dumps(hl))}</font>", SMALL)
    P("6.2 Latency measured in Codespaces", H2)
    lat = cs.get("latency_table", [])
    if lat:
        table([["Setting", "Requests", "Median latency_ms", "Min–max latency_ms", "Mean new words", "Client round trip (public URL), median ms"]] +
              [[esc(r["setting"]), str(r["n"]), str(r["median_ms"]), f"{r['min_ms']}–{r['max_ms']}", f(r["mean_words"], 0),
                str(r.get("client_median_ms", "—"))] for r in lat],
              [4.4 * cm, 1.6 * cm, 2.2 * cm, 2.6 * cm, 1.9 * cm, W - 12.7 * cm])
    if cs.get("note"):
        P(cs["note"])
else:
    P("<b>[Codespaces measurements pending]</b>")

# ------------------------------------------------------------------ 7. UI
P("7. User interface", H1)
P("Tool: a single static page in plain HTML, CSS and JavaScript (<font face='Courier'>ui/</font>), no framework and no "
  "build step, served with <font face='Courier'>python -m http.server 5500 --directory ui</font>. The API address lives in "
  "one setting, <font face='Courier'>ui/config.js</font> (<font face='Courier'>window.API_URL</font>, the public "
  "Codespaces URL of port 8000). The page sends <font face='Courier'>POST /chat</font> directly from the browser "
  "(CORS enabled), lets the user set max_new_tokens and temperature, shows the answer with its latency_ms, labels every "
  "answer as an AI-generated imitation, shows a health badge from <font face='Courier'>GET /health</font>, and shows a red "
  "error box when the API cannot be reached or returns an error (422 validation messages are listed per field).")
for name, cap in [("ui_answer.png", "Figure 2 — A complete question and answer through the deployed Codespaces API, with latency_ms."),
                  ("ui_error.png", "Figure 3 — Error state: the API rejects a blank question with HTTP 422 and the UI shows its message.")]:
    img(SHOTS / name, W * 0.92, cap)

# ------------------------------------------------------------------ 8. team
story.append(PageBreak())
P("8. Team work", H1)
if team and team.get("members"):
    members = team["members"]
    if any(m.get("contribution") for m in members):          # "who did what", when the team has filled it in
        table([["Member", "Student ID", "Contribution"]] +
              [[esc(m["name"]), esc(m.get("student_id") or ""), esc(m.get("contribution") or "")] for m in members],
              [5.2 * cm, 2.4 * cm, W - 7.6 * cm])
    else:
        table([["Member", "Student ID"]] + [[esc(m["name"]), esc(m.get("student_id") or "")] for m in members],
              [7.0 * cm, 3.4 * cm])
    if team.get("note"):
        P(esc(team["note"]))
P("Every member is expected to be able to explain each stage; the README contains a short walkthrough of the whole "
  "pipeline for that purpose.", SMALL)

# ------------------------------------------------------------------ 9. limitations and ethics
P("9. Limitations and ethics", H1)
P("<b>Invented statements attributed to a real person.</b> The model speaks in the first person as a real, living public "
  "figure. It produces fluent, confident text that he never said — including opinions, numbers, dates and claims about "
  "companies, people and politics. Out of context (a screenshot, a quote on social media) such text can be mistaken for "
  "a genuine quote, damage the person's reputation, move markets, or be used for scams and disinformation. Our "
  "evaluation shows this directly: in Section 4.5 the model answers a question about schooling with invented personal "
  "facts, in fluent first person.")
P("<b>What we did to reduce the risk:</b> the system prompt and the model card describe it as an imitation; the UI labels "
  "every answer \"AI-generated imitation — not a real Elon Musk quote\"; the API is stateless and does not store questions or answers; the "
  "training data is public interview material with source links for every pair; and we do not claim factual accuracy.")
P("<b>Further mitigations</b> for anything beyond a course demo: watermark or prefix generated text; refuse or deflect "
  "questions about private life, health, legal matters, elections and financial advice; add a retrieval step over the "
  "real transcripts so answers can cite what he actually said and say \"I don't know\" otherwise; rate-limit and "
  "authenticate the public endpoint (port 8000 is public only for grading); evaluate on adversarial prompts (defamation, "
  "hate, impersonation for fraud) before any release; obtain consent from the person for a production persona.")
P("<b>Other limitations:</b> small single-speaker dataset dominated by a few podcasts and frozen in 2013–2023; transcripts "
  "were edited and partly translated by a third party; the 3B model has limited world knowledge and can repeat itself; "
  "evaluation uses an automatic 8B judge and no human ratings, so absolute scores should be read as relative signals; "
  "CPU latency in Codespaces is several seconds per answer.")

# ------------------------------------------------------------------ build


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(1.8 * cm, 1.1 * cm, "Talk Like Elon — AI Platforms course project, Alexandria University")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(ROOT / "report.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                        topMargin=1.6 * cm, bottomMargin=1.7 * cm, title="Talk Like Elon — Project Report",
                        author=(team or {}).get("team_id") or "Talk Like Elon team")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print("wrote", ROOT / "report.pdf")
