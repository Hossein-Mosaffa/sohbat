"""Step 2: extract all of Rumi's works from the Ganjoor database into data/rumi.jsonl.

Usage:  uv run extract_rumi.py data/ganjoor.s3db

Each line of the output is one poem or prose section, with its place in the book
(the "path"), its Ganjoor URL if the database has one, and its text:
- poetry: one beyt per line, the two hemistichs joined with " / "
- prose:  one paragraph per line
"""

import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

POET_NAME = "مولانا"
OUTPUT = Path("data/rumi.jsonl")

if len(sys.argv) != 2 or not Path(sys.argv[1]).is_file():
    sys.exit("Usage: uv run extract_rumi.py path/to/ganjoor-database-file")

db = sqlite3.connect(f"file:{Path(sys.argv[1]).resolve()}?mode=ro", uri=True)

poet = db.execute("SELECT id, cat_id FROM poet WHERE name = ?", (POET_NAME,)).fetchone()
if not poet:
    sys.exit(f"Poet {POET_NAME!r} not found")
poet_id, root_cat = poet


def verses_to_text(rows):
    """Turn hemistich rows into text.

    position 0 = first hemistich of a beyt, 1 = second hemistich.
    Any other position (prose paragraphs, refrain lines in tarji-band poems)
    becomes its own line.
    Returns (text, number_of_units, kind).
    """
    lines, first_half = [], None
    prose = 0
    for _, position, text in rows:
        text = (text or "").strip()
        if not text:
            continue
        if position == 0:
            if first_half:                 # a first half with no second half: keep it alone
                lines.append(first_half)
            first_half = text
        elif position == 1 and first_half:
            lines.append(f"{first_half} / {text}")
            first_half = None
        else:
            if first_half:
                lines.append(first_half)
                first_half = None
            lines.append(text)
            if position not in (0, 1):
                prose += 1
    if first_half:
        lines.append(first_half)
    kind = "prose" if lines and prose >= len(lines) / 2 else "verse"
    return "\n".join(lines), len(lines), kind


def walk(cat_id, path):
    """Visit a category and everything under it, in order. Yields (poem_row, path)."""
    for poem in db.execute("SELECT id, title, url FROM poem WHERE cat_id = ? ORDER BY id", (cat_id,)):
        yield poem, path
    for sub_id, sub_name in db.execute(
            "SELECT id, text FROM cat WHERE parent_id = ? ORDER BY id", (cat_id,)):
        yield from walk(sub_id, path + [sub_name])


OUTPUT.parent.mkdir(exist_ok=True)
stats, kinds, total_units = Counter(), Counter(), 0
first_record = None

with OUTPUT.open("w", encoding="utf-8") as out:
    for book_id, book in db.execute(
            "SELECT id, text FROM cat WHERE parent_id = ? ORDER BY id", (root_cat,)).fetchall():
        for (poem_id, title, url), path in walk(book_id, [book]):
            rows = db.execute(
                "SELECT vorder, position, text FROM verse WHERE poem_id = ? ORDER BY vorder",
                (poem_id,)).fetchall()
            text, units, kind = verses_to_text(rows)
            if not text:
                continue
            record = {
                "poem_id": poem_id,
                "book": book,
                "path": " > ".join(path + [title]),
                "title": title,
                "url": url or "",
                "kind": kind,
                "units": units,      # beyts for poetry, paragraphs for prose
                "text": text,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats[book] += 1
            kinds[(book, kind)] += 1
            total_units += units
            first_record = first_record or record

db.close()

print(f"Saved {sum(stats.values()):,} sections ({total_units:,} beyts/paragraphs) to {OUTPUT}\n")
print("Sections per book:")
for book, n in stats.items():
    detail = ", ".join(f"{k}: {kinds[(book, k)]}" for k in ("verse", "prose") if kinds[(book, k)])
    print(f"   {book}: {n:,} ({detail})")

if first_record:
    print("\nFirst record:")
    preview = dict(first_record, text=first_record["text"][:300] + " ...")
    print(json.dumps(preview, ensure_ascii=False, indent=2))
print(f"\nSize on disk: {OUTPUT.stat().st_size / 1_000_000:.1f} MB")
