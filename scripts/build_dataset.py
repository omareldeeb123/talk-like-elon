"""Build the interviewer-question / Elon-Musk-answer dataset (data/elon_qa.json).

Source: English transcripts on https://elon-musk-interviews.com (a WordPress.com
site; posts are fetched through the public WordPress REST API, which returns the
same HTML that the site renders).

Pipeline
  1. fetch all posts of the "english" category (cached in data/raw/, git-ignored)
  2. parse every <p> into speaker turns: a paragraph that starts with a bold
     "<strong>Speaker:</strong>" opens a new turn, an unlabeled paragraph
     continues the previous speaker's turn
  3. clean turns: timestamps, translator stage directions / glosses in italics,
     (laughs) / (applause) markers, typographic quotes
  4. classify speakers: ELON, INTERVIEWER (hosts, moderators, audience) or
     OTHER (co-guests, colleagues, producers) -> answers that follow an OTHER
     turn are dropped because the "question" did not come from an interviewer
  5. build pairs: INTERVIEWER turn -> following ELON turn; short interviewer
     backchannels ("Right.", "Wow.") inside a long answer are removed and the
     answer is merged; context-dependent micro follow-ups ("Why?") are dropped
  6. filter + deduplicate (exact and near-duplicate answers; the site publishes
     several interviews both in parts and as an "all-in-one" post)
  7. split by interview group (no interview appears in both splits), seed 3407

Run:  python scripts/build_dataset.py
"""
from __future__ import annotations

import collections
import hashlib
import html
import json
import random
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup, NavigableString

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT = ROOT / "data" / "elon_qa.json"
STATS = ROOT / "data" / "dataset_stats.json"

API = "https://public-api.wordpress.com/wp/v2/sites/elonmuskinterviews.wordpress.com"
SITE = "https://elon-musk-interviews.com"
ENGLISH_CATEGORY = 3205
SEED = 3407
EVAL_FRACTION = 0.12

MIN_ANSWER_WORDS = 8
MAX_ANSWER_WORDS = 300          # longer answers are cut at a sentence boundary
MIN_QUESTION_WORDS = 3
MAX_QUESTION_CHARS = 1500       # API accepts 2000; keep the tail (the actual question)
BACKCHANNEL_MAX_WORDS = 5

# ---------------------------------------------------------------- speakers
ELON_LABELS = {"elon musk", "elon", "eon musk", "musk", "elon musk (voice-over)"}

# Speakers whose turns are NOT interviewer questions: co-guests, colleagues on
# stage, family members and producers. An Elon turn that follows one of them is
# a reply to a colleague, not to an interviewer, so the pair is ambiguous.
OTHER_LABELS = {
    "kimbal", "maye", "drew baglino", "zach kirkhorn", "shivon zilis", "yoel roth",
    "franz von holzhausen", "andrej karpathy", "ashok elluswamy", "milan kovac",
    "ganesh venkataramanan", "bill chang", "ai team member", "ian glow",
    "jamie", "jaime", "jami", "speaker a on stage", "speaker a",
    # Neuralink engineers answering in the 2020 demo Q&A
    "gil", "max", "dj", "matthew", "ian", "felix", "sam", "joel", "paul", "zack",
    "autumn", "joey", "dan", "robin", "team member",
    # Tesla staff on stage at Battery Day 2020
    "speaker b on stage", "scott", "peter", "tony", "turner", "rodney westmoreland",
    # unattributable
    "crosstalk", "speaker",
}

# Multi-part posts and their "all-in-one" duplicates belong to one interview group.
GROUPS = {
    "jre-1169-2018": [242, 280, 310, 342, 393, 1264],
    "jre-1470-2020": [430, 671, 833, 856, 1080],
    "khan-academy-2013": [1281, 1357, 1377],
    "tesla-asm-battery-day-2020": [877, 947, 1090, 1189, 1310],
    "lex-fridman-252-2021": [2226, 2253, 2288, 2317, 2374],
    "ted-2022-giga-texas": [2447, 2498],
    "codecon-2021": [2068, 2097],
    "third-row-tesla-2021": [1551, 1673, 1742],
    "neuralink-demo-2020": [1408, 1474],
    "tesla-ai-day-2021": [1770, 1930, 2135],
    "ron-baron-2022": [2631, 2657],
    "axel-springer-award-2020": [172, 458],
}
POST_TO_GROUP = {pid: g for g, pids in GROUPS.items() for pid in pids}

LABEL_RE = re.compile(r"^[A-Z][\w .'’@\-]{0,48}$")
TIMESTAMP_RE = re.compile(r"\(\s*…?\s*\d{1,2}:\d{2}(?::\d{2})?\s*\)\.?")
STAGE_RE = re.compile(
    r"\((?:[^()]*\b(?:laugh\w*|applause|inaudible|crosstalk|chuckl\w*|giggl\w*|hooting|"
    r"honking|singing|sighs?|pause|unintelligible|clapping)\b[^()]*)\)",
    re.I,
)
EMPTY_PARENS_RE = re.compile(r"\(\s*[,.;:–-]?\s*\)")
FOLLOWUP_RE = re.compile(
    r"^(why|how so|how|like what|really|such as|meaning|what do you mean|"
    r"and then|which is|for example|so what|what else|is it|is that|why not|"
    r"how come|what about|and what|which one|in what way|okay|so)\b",
    re.I,
)


def norm_label(raw: str) -> str:
    lab = html.unescape(raw).replace("\xa0", " ")
    lab = re.sub(r"\(.*$", "", lab)            # "Lex Fridman: (" -> "Lex Fridman"
    lab = lab.strip().rstrip(":").strip()
    return re.sub(r"\s+", " ", lab)


def role_of(label: str) -> str:
    low = label.lower()
    if low in ELON_LABELS:
        return "ELON"
    if low in OTHER_LABELS:
        return "OTHER"
    return "INTERVIEWER"


def fix_label_typos(label: str) -> str:
    return {"Lex Friman": "Lex Fridman", "Eon Musk": "Elon Musk", "Jaime": "Jamie",
            "Jami": "Jamie"}.get(label, label)


# ---------------------------------------------------------------- fetching
def fetch_posts() -> list[dict]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = RAW_DIR / "posts_english.json"
    if cache.exists():
        return json.loads(cache.read_text())
    posts, page = [], 1
    headers = {"User-Agent": "AlexU-AI-Platforms-course-project/1.0 (educational dataset builder)"}
    while True:
        r = requests.get(f"{API}/posts", params={"categories": ENGLISH_CATEGORY,
                         "per_page": 100, "page": page}, headers=headers, timeout=60)
        if r.status_code == 400:   # past the last page
            break
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        posts.extend(batch)
        if page >= int(r.headers.get("X-WP-TotalPages", 1)):
            break
        page += 1
        time.sleep(1)
    cache.write_text(json.dumps(posts, ensure_ascii=False))
    return posts


# ---------------------------------------------------------------- parsing
def clean_text(t: str) -> str:
    t = html.unescape(t).replace("\xa0", " ")
    t = TIMESTAMP_RE.sub(" ", t)
    t = STAGE_RE.sub(" ", t)
    t = EMPTY_PARENS_RE.sub(" ", t)
    t = (t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
          .replace("„", '"').replace("&#8211;", "–"))
    t = re.sub(r"\s+([,.;:?!])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def strip_italic_notes(p) -> None:
    """Remove translator notes / stage directions that the site sets in italics."""
    for em in list(p.find_all(["em", "i"])):
        txt = em.get_text(" ", strip=True)
        prev_s = em.previous_sibling if isinstance(em.previous_sibling, NavigableString) else ""
        next_s = em.next_sibling if isinstance(em.next_sibling, NavigableString) else ""
        wrapped = str(prev_s).rstrip().endswith("(") and str(next_s).lstrip().startswith(")")
        if txt.startswith("(") or txt.startswith("[") or wrapped or em.find("a"):
            em.decompose()


def parse_turns(post: dict) -> list[dict]:
    soup = BeautifulSoup(post["content"]["rendered"], "html.parser")
    turns: list[dict] = []
    for p in soup.find_all("p"):
        # whole-paragraph italics = editorial intro / outro, not speech
        plain = p.get_text(" ", strip=True)
        if not plain:
            continue
        ems = "".join(e.get_text(" ", strip=True) for e in p.find_all("em"))
        if len(ems) >= 0.9 * len(plain):
            continue
        strong = p.find("strong")
        label = None
        if strong is not None:
            stext = strong.get_text(" ", strip=True)
            lab = norm_label(stext)
            # the bold label must open the paragraph
            if lab and plain.startswith(stext[: max(1, len(stext) - 1)]) and LABEL_RE.match(lab):
                label = fix_label_typos(lab)
                strong.decompose()
        strip_italic_notes(p)
        for br in p.find_all("br"):
            br.replace_with(" ")
        text = p.get_text()
        if label is not None:
            text = re.sub(r"^\s*[:：]\s*", "", text)
        text = clean_text(text)
        if label is None:
            if turns and text:
                turns[-1]["text"] += " " + text      # continuation paragraph
            continue
        if not text:
            continue
        turns.append({"label": label, "role": role_of(label), "text": text})
    # merge consecutive turns by the same speaker
    merged: list[dict] = []
    for t in turns:
        if merged and merged[-1]["label"] == t["label"]:
            merged[-1]["text"] += " " + t["text"]
        else:
            merged.append(dict(t))
    return merged


# ---------------------------------------------------------------- pairing
def words(t: str) -> list[str]:
    return re.findall(r"[\w'’-]+", t)


def is_backchannel(t: str) -> bool:
    return len(words(t)) <= BACKCHANNEL_MAX_WORDS and "?" not in t


def truncate_words(t: str, max_words: int) -> tuple[str, bool]:
    if len(words(t)) <= max_words:
        return t, False
    sents = re.split(r"(?<=[.!?])\s+", t)
    out, n = [], 0
    for s in sents:
        k = len(words(s))
        if n + k > max_words:
            break
        out.append(s)
        n += k
    if not out:  # one gigantic sentence
        return " ".join(t.split()[:max_words]).rstrip(",;:") + "…", True
    return " ".join(out), True


def trim_question(q: str) -> tuple[str, bool]:
    if len(q) <= MAX_QUESTION_CHARS:
        return q, False
    sents = re.split(r"(?<=[.!?])\s+", q)
    out: list[str] = []
    for s in reversed(sents):
        if sum(len(x) + 1 for x in out) + len(s) > MAX_QUESTION_CHARS:
            break
        out.insert(0, s)
    return (" ".join(out) if out else q[-MAX_QUESTION_CHARS:]), True


def build_pairs(post: dict, turns: list[dict], reasons: collections.Counter) -> list[dict]:
    pairs = []
    n = len(turns)
    i = 0
    while i < n - 1:
        q, a = turns[i], turns[i + 1]
        if a["role"] != "ELON":
            i += 1
            continue
        if q["role"] == "ELON":
            i += 1
            continue
        if q["role"] == "OTHER":
            reasons["question_from_non_interviewer"] += 1
            i += 1
            continue
        # merge Elon's answer across interviewer backchannels ("Right.", "Yeah.")
        parts = [a["text"]]
        j = i + 2
        while (j + 1 < n and turns[j]["role"] == "INTERVIEWER" and is_backchannel(turns[j]["text"])
               and turns[j + 1]["role"] == "ELON"):
            parts.append(turns[j + 1]["text"])
            j += 2
        question, answer = q["text"], " ".join(parts)
        i = j - 1 if j - 1 > i else i + 1

        qw = len(words(question))
        if is_backchannel(question) and qw < MIN_QUESTION_WORDS:
            reasons["question_is_backchannel"] += 1
            continue
        if qw < MIN_QUESTION_WORDS:
            reasons["question_too_short"] += 1
            continue
        if qw <= 6 and FOLLOWUP_RE.match(question):
            reasons["context_dependent_followup"] += 1
            continue
        if qw < 8 and "?" not in question:
            # short remark ("It is insane.") - Elon's reply only makes sense in context
            reasons["short_non_question_remark"] += 1
            continue
        if len(words(answer)) < MIN_ANSWER_WORDS:
            reasons["answer_too_short"] += 1
            continue
        question, q_trim = trim_question(question)
        answer, a_trunc = truncate_words(answer, MAX_ANSWER_WORDS)
        if len(words(answer)) < MIN_ANSWER_WORDS:
            reasons["answer_too_short"] += 1
            continue
        pairs.append({
            "question": question,
            "answer": answer,
            "interviewer": q["label"],
            "answer_truncated": a_trunc,
            "question_trimmed": q_trim,
        })
    return pairs


# ---------------------------------------------------------------- dedup
def norm_for_hash(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def shingles(t: str, k: int = 6) -> set[str]:
    toks = norm_for_hash(t).split()
    return {" ".join(toks[i:i + k]) for i in range(max(1, len(toks) - k + 1))}


def dedup(pairs: list[dict], reasons: collections.Counter) -> list[dict]:
    seen_exact: set[str] = set()
    kept: list[dict] = []
    index: dict[str, list[int]] = collections.defaultdict(list)
    kept_sh: list[set[str]] = []
    for p in pairs:
        key = hashlib.sha1((norm_for_hash(p["question"]) + "||" + norm_for_hash(p["answer"]))
                           .encode()).hexdigest()
        akey = hashlib.sha1(norm_for_hash(p["answer"]).encode()).hexdigest()
        if key in seen_exact or akey in seen_exact:
            reasons["duplicate_exact"] += 1
            continue
        sh = shingles(p["answer"])
        cands = collections.Counter()
        for s in sh:
            for idx in index.get(s, ()):
                cands[idx] += 1
        dup = False
        for idx, inter in cands.most_common(5):
            jac = inter / len(sh | kept_sh[idx])
            if jac >= 0.6:
                dup = True
                break
        if dup:
            reasons["duplicate_near"] += 1
            continue
        seen_exact.update((key, akey))
        for s in sh:
            index[s].append(len(kept))
        kept_sh.append(sh)
        kept.append(p)
    return kept


# ---------------------------------------------------------------- main
def main() -> None:
    posts = fetch_posts()
    posts = [p for p in posts if ENGLISH_CATEGORY in p["categories"]]
    # parts were published before their "all-in-one" versions -> date order keeps parts
    posts.sort(key=lambda p: (p["date"], p["id"]))
    reasons: collections.Counter = collections.Counter()
    all_pairs: list[dict] = []
    per_post = {}
    for post in posts:
        turns = parse_turns(post)
        pairs = build_pairs(post, turns, reasons)
        title = clean_text(BeautifulSoup(post["title"]["rendered"], "html.parser").get_text())
        group = POST_TO_GROUP.get(post["id"], post["slug"])
        url = post["link"].replace("https://elonmuskinterviews.wordpress.com", SITE)
        for k, p in enumerate(pairs):
            p.update({"interview_id": group, "post_id": post["id"], "source_title": title,
                      "source_url": url, "published": post["date"][:10], "turn_index": k})
        per_post[post["id"]] = {"title": title, "turns": len(turns), "raw_pairs": len(pairs),
                                "elon_turns": sum(t["role"] == "ELON" for t in turns)}
        all_pairs.extend(pairs)
    raw_count = len(all_pairs)
    pairs = dedup(all_pairs, reasons)

    # ---------------- split by interview group
    by_group = collections.defaultdict(list)
    for p in pairs:
        by_group[p["interview_id"]].append(p)
    total = len(pairs)
    rng = random.Random(SEED)
    groups = sorted(by_group)
    rng.shuffle(groups)
    eval_groups, n_eval = [], 0
    for g in groups:
        size = len(by_group[g])
        if size > 0.08 * total or size < 5:   # keep huge podcasts in train, skip tiny ones
            continue
        if n_eval >= EVAL_FRACTION * total:
            break
        eval_groups.append(g)
        n_eval += size
    for p in pairs:
        p["split"] = "eval" if p["interview_id"] in eval_groups else "train"

    # stable ids
    out = []
    for p in pairs:
        pid = f"{p['interview_id']}-{p['post_id']}-{p['turn_index']:03d}"
        out.append({"id": pid, "split": p["split"], "question": p["question"], "answer": p["answer"],
                    "interview_id": p["interview_id"], "interviewer": p["interviewer"],
                    "source_title": p["source_title"], "source_url": p["source_url"],
                    "published": p["published"], "answer_truncated": p["answer_truncated"],
                    "question_trimmed": p["question_trimmed"]})

    # leakage check: identical normalized question or answer across splits
    tr_q = {norm_for_hash(x["question"]) for x in out if x["split"] == "train"}
    tr_a = {norm_for_hash(x["answer"]) for x in out if x["split"] == "train"}
    leak = [x["id"] for x in out if x["split"] == "eval" and
            (norm_for_hash(x["question"]) in tr_q or norm_for_hash(x["answer"]) in tr_a)]

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    split_counts = collections.Counter(x["split"] for x in out)
    aw = [len(words(x["answer"])) for x in out]
    qw = [len(words(x["question"])) for x in out]
    stats = {
        "source": SITE, "api": API, "english_posts": len(posts), "interview_groups": len(by_group),
        "raw_pairs_before_dedup": raw_count, "final_pairs": total,
        "split_counts": dict(split_counts), "eval_interviews": sorted(eval_groups),
        "train_interviews": sorted(set(by_group) - set(eval_groups)),
        "excluded": dict(reasons), "cross_split_exact_duplicates": leak,
        "answers_truncated": sum(x["answer_truncated"] for x in out),
        "questions_trimmed": sum(x["question_trimmed"] for x in out),
        "answer_words": {"mean": round(sum(aw) / len(aw), 1), "max": max(aw), "min": min(aw)},
        "question_words": {"mean": round(sum(qw) / len(qw), 1), "max": max(qw), "min": min(qw)},
        "pairs_per_interview": {g: len(v) for g, v in sorted(by_group.items(), key=lambda kv: -len(kv[1]))},
        "per_post": per_post, "seed": SEED,
        "filters": {"MIN_ANSWER_WORDS": MIN_ANSWER_WORDS, "MAX_ANSWER_WORDS": MAX_ANSWER_WORDS,
                    "MIN_QUESTION_WORDS": MIN_QUESTION_WORDS, "MAX_QUESTION_CHARS": MAX_QUESTION_CHARS,
                    "BACKCHANNEL_MAX_WORDS": BACKCHANNEL_MAX_WORDS, "near_dup_jaccard_6gram": 0.6},
    }
    STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k not in ("per_post", "pairs_per_interview")},
                     indent=1))
    print("pairs per interview:", stats["pairs_per_interview"])
    if leak:
        print("WARNING cross-split duplicates:", leak, file=sys.stderr)


if __name__ == "__main__":
    main()
