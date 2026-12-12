"""Core logic: split documents into clauses, align old/new clauses, explain changes with an LLM."""
import difflib
import json
import re
import time
from dataclasses import dataclass, field

import numpy as np

CLAUSE_START = re.compile(r"^\s*(\d+(\.\d+)*[.)]|\([a-zA-Z0-9]{1,4}\)|[A-Z][.)])\s+")
PAGE_NUMBER = re.compile(r"\s*(page\s+)?\d+(\s+of\s+\d+)?\s*", re.I)


def read_document(file_bytes, filename):
    """Return the plain text of a PDF or TXT file."""
    if filename.lower().endswith(".pdf"):
        import fitz  # PyMuPDF

        pdf = fitz.open(stream=file_bytes, filetype="pdf")
        return "\n".join(page.get_text() for page in pdf)
    return file_bytes.decode("utf-8", errors="ignore")


def split_into_chunks(text, max_words=90):
    """Split text into clause-sized chunks."""
    paragraphs, current = [], []
    for raw in text.replace("\r", "").split("\n"):
        line = raw.strip()
        if not line:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        if PAGE_NUMBER.fullmatch(line):
            continue
        if CLAUSE_START.match(line) and current:
            paragraphs.append(" ".join(current))
            current = []
        current.append(line)
    if current:
        paragraphs.append(" ".join(current))

    chunks = []
    for p in paragraphs:
        if len(p.split()) <= max_words:
            chunks.append(p)
            continue
        buf, count = [], 0
        for sentence in re.split(r"(?<=[.!?])\s+", p):
            n = len(sentence.split())
            if buf and count + n > max_words:
                chunks.append(" ".join(buf))
                buf, count = [], 0
            buf.append(sentence)
            count += n
        if buf:
            chunks.append(" ".join(buf))
    return [c for c in chunks if len(c.split()) >= 4]


def _norm(text):
    """Normalise for comparison: ignore clause numbers (they shift between versions), case and spacing."""
    text = CLAUSE_START.sub("", text, count=1)
    return re.sub(r"\s+", " ", text.lower()).strip()


@dataclass
class Change:
    kind: str  # modified | added | removed
    old_text: str
    new_text: str
    similarity: float
    position: float = 0.0
    impact: str = "unclear"
    summary: str = ""
    details: list = field(default_factory=list)


def align_documents(old_chunks, new_chunks, embedder, min_sim=0.55, same_ratio=0.985):
    """Match old clauses to new clauses. Returns (changes, number_unchanged)."""
    changes, unchanged = [], 0
    used_old, used_new, matches = set(), set(), []

    if old_chunks and new_chunks:
        old_emb = np.asarray(embedder.encode(old_chunks, normalize_embeddings=True))
        new_emb = np.asarray(embedder.encode(new_chunks, normalize_embeddings=True))
        sim = old_emb @ new_emb.T
        for flat in np.argsort(-sim, axis=None):
            i, j = divmod(int(flat), sim.shape[1])
            if sim[i, j] < min_sim:
                break
            if i in used_old or j in used_new:
                continue
            used_old.add(i)
            used_new.add(j)
            matches.append((i, j, float(sim[i, j])))

    for i, j, s in matches:
        ratio = difflib.SequenceMatcher(None, _norm(old_chunks[i]), _norm(new_chunks[j])).ratio()
        if ratio >= same_ratio:
            unchanged += 1
        else:
            changes.append(Change("modified", old_chunks[i], new_chunks[j], s, position=j))
    for i, chunk in enumerate(old_chunks):
        if i not in used_old:
            pos = i / max(len(old_chunks), 1) * len(new_chunks)
            changes.append(Change("removed", chunk, "", 0.0, position=pos))
    for j, chunk in enumerate(new_chunks):
        if j not in used_new:
            changes.append(Change("added", "", chunk, 0.0, position=j))

    changes.sort(key=lambda c: c.position)
    return changes, unchanged


SYSTEM_PROMPT = """You are an expert at comparing two versions of a rule, policy or regulation.
You will be shown an OLD clause and/or a NEW clause. Explain what changed in meaning.
Reply with ONLY a JSON object, no other text, with these keys:
"impact": one of "stricter", "relaxed", "neutral", "cosmetic", "unclear"
  (stricter = harder for the people who must comply; relaxed = easier;
   neutral = meaning changed but neither; cosmetic = only wording or format changed, same meaning)
"summary": one plain-English sentence a non-expert can understand
"details": a list of short strings, one per concrete change, e.g. "deadline: 30 days -> 15 days"
Be precise with numbers, dates and amounts. Do not invent facts that are not in the text."""


def build_prompt(change):
    if change.kind == "modified":
        return f"OLD clause:\n{change.old_text}\n\nNEW clause:\n{change.new_text}"
    if change.kind == "added":
        return f"This clause is NEW in the updated version (it did not exist before):\n{change.new_text}"
    return f"This clause was REMOVED in the updated version:\n{change.old_text}"


def parse_json(text):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("model reply did not contain JSON")
    return json.loads(text[start : end + 1])


def explain_changes(changes, client, model, max_calls=40, progress=None):
    """Ask the LLM to explain each change. Fills impact/summary/details in place."""
    calls = 0
    for n, change in enumerate(changes):
        if progress:
            progress(n, len(changes))
        if calls >= max_calls:
            change.summary = "Not analysed (LLM call limit reached)."
            continue
        calls += 1
        try:
            response = None
            for attempt in range(4):  # retry if Groq's free-tier rate limit is hit
                try:
                    response = client.chat.completions.create(
                        model=model,
                        max_tokens=1500,
                        temperature=0,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": build_prompt(change)},
                        ],
                    )
                    break
                except Exception as exc:
                    if "429" in str(exc) and attempt < 3:
                        time.sleep(10 * (attempt + 1))
                    else:
                        raise
            time.sleep(2)  # stay under the free-tier limit of 30 requests per minute
            data = parse_json(response.choices[0].message.content)
            change.impact = str(data.get("impact", "unclear")).lower()
            change.summary = str(data.get("summary", ""))
            details = data.get("details", [])
            change.details = [str(d) for d in details] if isinstance(details, list) else [str(details)]
        except Exception as exc:  # keep going even if one call fails
            change.summary = f"LLM analysis failed: {exc}"
    if progress:
        progress(len(changes), len(changes))
    return changes