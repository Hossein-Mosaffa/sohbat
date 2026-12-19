"""Step 4a: embed every chunk in data/chunks.jsonl and save them in a Chroma database.

Usage:  uv run build_index.py

Safe to stop and run again: chunks that are already saved are skipped,
so you never pay twice for the same embeddings.
"""

import json
import time
from pathlib import Path

import chromadb

from embedder import collection_name, make_embedder

CHUNKS = Path("data/chunks.jsonl")
DB_DIR = Path("data/chroma")
STEP = 256          # chunks embedded and saved per round

chunks = [json.loads(line) for line in CHUNKS.open(encoding="utf-8")]
embedder = make_embedder()
model = embedder.model

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_or_create_collection(
    collection_name(model),
    embedding_function=None,                 # we supply our own vectors
    metadata={"hnsw:space": "cosine", "model": model},
)

done = set(collection.get(include=[])["ids"])
todo = [c for c in chunks if c["chunk_id"] not in done]
print(f"Model: {model}")
print(f"{len(chunks):,} chunks in total, {len(done):,} already saved, {len(todo):,} to embed.")

start = time.time()
for i in range(0, len(todo), STEP):
    batch = todo[i:i + STEP]
    vectors = embedder.embed([c["search_text"] for c in batch])
    collection.add(
        ids=[c["chunk_id"] for c in batch],
        embeddings=vectors,
        documents=[c["text"] for c in batch],
        metadatas=[{k: c[k] for k in ("poem_id", "book", "path", "title", "url", "kind",
                                      "first", "last", "of")} for c in batch],
    )
    n = i + len(batch)
    rate = n / (time.time() - start)
    print(f"   {n:,}/{len(todo):,} embedded  (about {(len(todo) - n) / rate / 60:.0f} min left)")

print(f"\nDone. The index now holds {collection.count():,} chunks, saved in {DB_DIR}/")
