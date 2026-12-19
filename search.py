"""Search the index with a question and show the closest passages.

Usage:
    uv run search.py "چرا از مرگ می‌ترسیم؟"
    uv run search.py "why do we suffer?" -k 3
    uv run search.py "داستان پیل در تاریکی" --mode keyword
    uv run search.py "داستان پیل در تاریکی" --mode rerank
"""

import argparse

from embedder import make_embedder
from retrieval import Retriever

parser = argparse.ArgumentParser()
parser.add_argument("question")
parser.add_argument("-k", type=int, default=5, help="how many results (default 5)")
parser.add_argument("--mode", default="rerank", choices=["hybrid", "vector", "keyword", "rerank"])
args = parser.parse_args()

embedder = make_embedder()
retriever = Retriever(embedder)
print(f"Model: {embedder.model}  |  mode: {args.mode}  |  {len(retriever.ids):,} chunks")

for rank, r in enumerate(retriever.search(args.question, k=args.k, mode=args.mode), 1):
    unit = "paragraphs" if r["kind"] == "prose" else "beyts"
    print(f"\n#{rank}  found by {r['found_by']}")
    print(f"    {r['path']}  ({unit} {r['first']}-{r['last']} of {r['of']})")
    if r["url"]:
        print(f"    {r['url']}")
    lines = r["text"].split("\n")
    for line in lines[:4]:
        print(f"    {line}")
    if len(lines) > 4:
        print("    ...")
