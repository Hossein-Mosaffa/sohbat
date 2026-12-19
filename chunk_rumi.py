"""Step 3: split data/rumi.jsonl into search-sized chunks, saved to data/chunks.jsonl.

Usage:  uv run chunk_rumi.py

Rules:
- Poems up to MAX_POEM_BEYTS beyts (most ghazals, every rubai) stay whole.
- Longer poems and Masnavi sections are cut into windows of WINDOW beyts that overlap by OVERLAP.
- Prose paragraphs are grouped into pieces of about PROSE_CHARS characters.

Every chunk keeps the original text (with diacritics, for display) and a plain version
(without diacritics, for search), plus which beyts or paragraphs it covers.
"""

import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

SOURCE = Path("data/rumi.jsonl")
OUTPUT = Path("data/chunks.jsonl")

MAX_POEM_BEYTS = 20
WINDOW = 12
OVERLAP = 2
PROSE_CHARS = 1200

# Persian/Arabic diacritics (harakat, tanvin, shadda, sukun, superscript alef) and tatweel
DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
SAME_LETTERS = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "هٔ"})


def plain(text: str) -> str:
    """Text for searching: no diacritics, standard Persian letters, single spaces."""
    text = DIACRITICS.sub("", text.translate(SAME_LETTERS))
    return re.sub(r"[ \t]+", " ", text).strip()


def windows(n: int, size: int, overlap: int):
    """(start, end) index pairs covering 0..n-1 in overlapping windows."""
    if n <= size:
        return [(0, n - 1)]
    out, start = [], 0
    while True:
        end = min(start + size - 1, n - 1)
        out.append((start, end))
        if end == n - 1:
            return out
        start = end - overlap + 1


def prose_groups(paragraphs: list[str], limit: int):
    """Group consecutive paragraphs up to about `limit` characters each."""
    groups, start, size = [], 0, 0
    for i, p in enumerate(paragraphs):
        if i > start and size + len(p) > limit:
            groups.append((start, i - 1))
            start, size = i, 0
        size += len(p)
    groups.append((start, len(paragraphs) - 1))
    return groups


def chunk_section(sec: dict) -> list[dict]:
    lines = sec["text"].split("\n")
    if sec["kind"] == "prose":
        ranges = prose_groups(lines, PROSE_CHARS)
    elif len(lines) <= MAX_POEM_BEYTS and sec["book"] != "مثنوی معنوی":
        ranges = [(0, len(lines) - 1)]
    else:
        ranges = windows(len(lines), WINDOW, OVERLAP)

    chunks = []
    for start, end in ranges:
        text = "\n".join(lines[start:end + 1])
        chunks.append({
            "chunk_id": f"{sec['poem_id']}:{start + 1}-{end + 1}",
            "poem_id": sec["poem_id"],
            "book": sec["book"],
            "path": sec["path"],
            "title": sec["title"],
            "url": sec["url"],
            "kind": sec["kind"],
            "first": start + 1,          # beyt or paragraph numbers, counting from 1
            "last": end + 1,
            "of": len(lines),
            "text": text,
            "plain": plain(text),
            # what we embed: location + title + text, without diacritics
            "search_text": plain(f"{sec['path']}\n{text}"),
        })
    return chunks


sections = [json.loads(line) for line in SOURCE.open(encoding="utf-8")]

# How long are sections in each book? (this is what the rules above are based on)
sizes = defaultdict(list)
for s in sections:
    sizes[s["book"]].append(s["units"])
print("Section length in beyts/paragraphs (median / 90% are shorter than / longest):")
for book, ns in sizes.items():
    ns = sorted(ns)
    p90 = ns[int(len(ns) * 0.9) - 1] if len(ns) >= 10 else ns[-1]
    print(f"   {book}: {statistics.median(ns):.0f} / {p90} / {ns[-1]}")

all_chunks = [c for s in sections for c in chunk_section(s)]
with OUTPUT.open("w", encoding="utf-8") as out:
    for c in all_chunks:
        out.write(json.dumps(c, ensure_ascii=False) + "\n")

per_book = defaultdict(int)
for c in all_chunks:
    per_book[c["book"]] += 1
chars = sorted(len(c["text"]) for c in all_chunks)
print(f"\nSaved {len(all_chunks):,} chunks to {OUTPUT}")
for book, n in per_book.items():
    print(f"   {book}: {n:,}")
print(f"Chunk length in characters: median {statistics.median(chars):.0f}, longest {chars[-1]:,}")

masnavi = next((c for c in all_chunks if c["book"] == "مثنوی معنوی" and c["first"] > 1), None)
if masnavi:
    print("\nExample (a Masnavi window):")
    print(json.dumps({k: masnavi[k] for k in ("chunk_id", "path", "first", "last", "of", "url")},
                     ensure_ascii=False, indent=2))
    print("text:  ", masnavi["text"].split("\n")[0])
    print("plain: ", masnavi["plain"].split("\n")[0])
