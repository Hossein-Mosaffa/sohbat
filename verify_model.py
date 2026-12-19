"""Check that the model on this computer produces the same vectors as Colab did.

Usage:  uv run verify_model.py

It re-embeds 20 chunks here and compares them with the vectors saved on Colab.
Cosine similarity should be about 0.99 or higher for every chunk. If it is much lower,
the local model is not computing the same thing, and search results will be wrong.
"""

import json
from pathlib import Path

import numpy as np

from embedder import collection_name, make_embedder

DATA = Path("data")
vectors = np.load(DATA / "embeddings.npy")
info = json.loads((DATA / "embedding_ids.json").read_text(encoding="utf-8"))
chunks = {c["chunk_id"]: c for c in map(json.loads, (DATA / "chunks.jsonl").open(encoding="utf-8"))}

embedder = make_embedder()
print(f"Local model: {embedder.model}   Colab model: {info['model']}\n")
if collection_name(embedder.model) != collection_name(info["model"]):
    raise SystemExit(
        "These are different models, so their vectors can't be compared.\n"
        "Set the local model in .env:\n"
        "    EMBEDDING_BACKEND=local\n"
        "    EMBEDDING_MODEL=models/bge-m3")

picks = np.linspace(0, len(info["ids"]) - 1, 20).astype(int)     # 20 chunks spread over all books
local = np.asarray(embedder.embed([chunks[info["ids"][i]]["search_text"] for i in picks]))
saved = vectors[picks]
local /= np.linalg.norm(local, axis=1, keepdims=True)
saved = saved / np.linalg.norm(saved, axis=1, keepdims=True)
sims = (local * saved).sum(axis=1)

print(f"Agreement with Colab: lowest {sims.min():.4f}, average {sims.mean():.4f}")
if sims.min() >= 0.99:
    print("OK: this computer reproduces Colab's vectors.")
else:
    print("PROBLEM: the local model gives different vectors. Paste this output in the chat.")
