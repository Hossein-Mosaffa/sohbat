"""Step 4 (Colab route): load the vectors made on Colab into the local Chroma database.

Usage:  uv run import_embeddings.py

Expects, in the data/ folder:
    data/chunks.jsonl          (from Step 3)
    data/embeddings.npy        (from Colab)
    data/embedding_ids.json    (from Colab)
No model is needed for this step and nothing is downloaded.
"""

import json
from pathlib import Path

import chromadb
import numpy as np

from embedder import collection_name

DATA = Path("data")
STEP = 1000

vectors = np.load(DATA / "embeddings.npy")
info = json.loads((DATA / "embedding_ids.json").read_text(encoding="utf-8"))
chunks = {c["chunk_id"]: c for c in map(json.loads, (DATA / "chunks.jsonl").open(encoding="utf-8"))}

ids = info["ids"]
if len(ids) != len(vectors):
    raise SystemExit(f"Mismatch: {len(ids)} ids but {len(vectors)} vectors.")
missing = [i for i in ids if i not in chunks]
if missing:
    raise SystemExit(f"{len(missing)} ids are not in chunks.jsonl (e.g. {missing[0]}). "
                     "Was chunks.jsonl changed after uploading it to Colab?")

name = collection_name(info["model"])
client = chromadb.PersistentClient(path=str(DATA / "chroma"))
try:
    client.delete_collection(name)          # start clean, so re-running never duplicates
except Exception:
    pass
collection = client.create_collection(
    name, embedding_function=None, metadata={"hnsw:space": "cosine", "model": info["model"]})

print(f"Model: {info['model']}  |  {len(ids):,} vectors of size {vectors.shape[1]}")
for s in range(0, len(ids), STEP):
    batch = ids[s:s + STEP]
    collection.add(
        ids=batch,
        embeddings=vectors[s:s + STEP].tolist(),
        documents=[chunks[i]["text"] for i in batch],
        metadatas=[{k: chunks[i][k] for k in ("poem_id", "book", "path", "title", "url", "kind",
                                              "first", "last", "of")} for i in batch],
    )
    print(f"   {min(s + STEP, len(ids)):,}/{len(ids):,}")

print(f"\nDone: collection '{name}' holds {collection.count():,} chunks in data/chroma/")
