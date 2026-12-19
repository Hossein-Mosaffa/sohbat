"""Measure how well each search mode finds the right passages for your test questions.

Usage:
    uv run evaluate.py                     # compare vector, keyword, hybrid and rerank
    uv run evaluate.py --verbose           # also show the result for every question
    uv run evaluate.py --modes hybrid
    uv run evaluate.py --backend openrouter --model openai/text-embedding-3-small

For each question in test_questions.jsonl, search returns the top 10 passages.
A passage counts as correct if its Ganjoor link is in the question's "relevant" list.

Scores (higher is better, 1.0 is perfect):
- Hit@1: share of questions where the first result is correct
- Hit@5: share of questions with a correct result somewhere in the top 5
- MRR:   average of 1/rank of the first correct result (1st = 1, 2nd = 0.5, 3rd = 0.33 ... missing = 0)
"""

import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--questions", default="test_questions.jsonl")
parser.add_argument("--modes", nargs="+", default=["vector", "keyword", "hybrid", "rerank"])
parser.add_argument("--backend", help="override EMBEDDING_BACKEND from .env")
parser.add_argument("--model", help="override EMBEDDING_MODEL from .env")
parser.add_argument("--verbose", action="store_true")
args = parser.parse_args()

from embedder import make_embedder  # noqa: E402  (this also loads .env)
if args.backend:
    os.environ["EMBEDDING_BACKEND"] = args.backend
if args.model:
    os.environ["EMBEDDING_MODEL"] = args.model

from retrieval import Retriever  # noqa: E402
from text_utils import plain  # noqa: E402

TOP = 10


def norm_url(url: str) -> str:
    return url.strip().rstrip("/").replace("http://", "https://").lower()


questions = [json.loads(line) for line in Path(args.questions).open(encoding="utf-8") if line.strip()]
embedder = make_embedder()
retriever = Retriever(embedder)
# Embed all questions once; every mode reuses the same vectors.
vectors = embedder.embed([plain(q["q"]) for q in questions], is_query=True)
print(f"Model: {embedder.model}  |  {len(questions)} questions\n")

summary = []
for mode in args.modes:
    hit1 = hit5 = 0
    reciprocal_ranks = []
    for q, vec in zip(questions, vectors):
        wanted = {norm_url(u) for u in q["relevant"]}
        results = retriever.search(q["q"], k=TOP, mode=mode, query_vector=vec)
        rank = next((i for i, r in enumerate(results, 1) if norm_url(r["url"]) in wanted), None)
        hit1 += rank == 1
        hit5 += bool(rank and rank <= 5)
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        if args.verbose:
            status = f"rank {rank}" if rank else "not in top 10"
            print(f"[{mode:7}] [{status:>13}]  {q['q']}")
            if rank != 1 and results:
                print(f"{'':27}first result: {results[0]['path'][:80]}")
    n = len(questions)
    summary.append((mode, hit1 / n, hit5 / n, sum(reciprocal_ranks) / n))
    if args.verbose:
        print()

print(f"{'mode':10} {'Hit@1':>6} {'Hit@5':>6} {'MRR':>6}")
for mode, h1, h5, mrr in summary:
    print(f"{mode:10} {h1:6.0%} {h5:6.0%} {mrr:6.2f}")
