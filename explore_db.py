"""Step 1: look inside the Ganjoor database without changing anything.

Usage:  uv run explore_db.py data/ganjoor.s3db
"""

import sqlite3
import sys
from pathlib import Path

if len(sys.argv) != 2 or not Path(sys.argv[1]).is_file():
    sys.exit("Usage: uv run explore_db.py path/to/ganjoor-database-file")

# Open read-only, so nothing in the file can be changed by accident.
db = sqlite3.connect(f"file:{Path(sys.argv[1]).resolve()}?mode=ro", uri=True)


def fmt(row):
    return " | ".join(str(x) for x in row)


def show(title, rows):
    print(f"\n=== {title} ===")
    for row in rows:
        print("  ", fmt(row))


# 1. Every table, its columns and how many rows it has
tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
print("=== Tables ===")
for t in tables:
    cols = [c[1] for c in db.execute(f'PRAGMA table_info("{t}")')]
    count = db.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
    print(f"   {t}: {count:,} rows | columns: {', '.join(cols)}")


def has(table, *columns):
    if table not in tables:
        return False
    cols = {c[1] for c in db.execute(f'PRAGMA table_info("{table}")')}
    return all(c in cols for c in columns)


# 2. Find Rumi, then the books and sections under him
if has("poet", "id", "name"):
    rumi = db.execute("SELECT * FROM poet WHERE name LIKE '%مولوی%' OR name LIKE '%مولانا%'").fetchall()
    show("Poet rows matching Rumi (مولوی / مولانا)", rumi)

    if rumi and has("poet", "cat_id") and has("cat", "id", "parent_id", "text"):
        cat_col = [c[1] for c in db.execute('PRAGMA table_info("poet")')].index("cat_id")
        root = rumi[0][cat_col]
        top = db.execute("SELECT id, text FROM cat WHERE parent_id = ?", (root,)).fetchall()
        show("Rumi's books (top-level categories)", top)
        for cat_id, name in top:
            subs = db.execute("SELECT COUNT(*) FROM cat WHERE parent_id = ?", (cat_id,)).fetchone()[0]
            poems = db.execute("SELECT COUNT(*) FROM poem WHERE cat_id = ?", (cat_id,)).fetchone()[0] \
                if has("poem", "cat_id") else "?"
            print(f"   {name}: {subs} sub-sections, {poems} poems directly inside")

# 3. One sample poem with its verses, to see how lines are stored
if has("poem", "id", "cat_id", "title") and has("verse", "poem_id"):
    sample = db.execute(
        "SELECT p.id, p.title FROM poem p JOIN cat c ON p.cat_id = c.id "
        "WHERE c.text LIKE '%دفتر اول%' ORDER BY p.id LIMIT 1").fetchone() \
        or db.execute("SELECT id, title FROM poem LIMIT 1").fetchone()
    if sample:
        print(f"\n=== Sample poem: id {sample[0]}, title: {sample[1]} ===")
        vcols = [c[1] for c in db.execute('PRAGMA table_info("verse")')]
        print("   verse columns:", vcols)
        for row in db.execute("SELECT * FROM verse WHERE poem_id = ? LIMIT 8", (sample[0],)):
            print("  ", fmt(row))

# 4. Does the file store meter (وزن) or rhyme information anywhere?
print("\n=== Columns that might hold meter or rhyme ===")
found = False
for t in tables:
    for c in db.execute(f'PRAGMA table_info("{t}")'):
        if any(k in c[1].lower() for k in ("vazn", "meter", "metre", "rhythm", "rhyme", "ghafie", "qafie")):
            print(f"   {t}.{c[1]}")
            found = True
if not found:
    print("   none found")

db.close()
