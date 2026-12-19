"""All search logic in one place. Used by search.py, evaluate.py and, later, the chat app.

Three ways to search:
- "vector":  embeddings in Chroma, finds passages by meaning (works across languages)
- "keyword": BM25, finds passages that share the question's words (good for names and exact terms)
- "hybrid":  both, merged with Reciprocal Rank Fusion (RRF)
- "rerank":  hybrid, then a cross-encoder reads the question with each of the top
             RERANK_POOL passages together and reorders them
"""

import json
import os
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

from embedder import collection_name
from text_utils import plain

CHUNKS = Path("data/chunks.jsonl")
DB_DIR = Path("data/chroma")
CANDIDATES = 30     # results taken from each search before merging
RRF_K = 60          # standard constant for Reciprocal Rank Fusion
RERANK_POOL = 20    # how many hybrid results the reranker reorders

# Very common Persian words that say nothing about the topic of a question.
STOPWORDS = set("""
از به با در که را و یا تا بر برای این آن اینکه آنکه هم نیز اگر چون چه چرا چگونه چطور کجا کی
کدام آیا هر همه هیچ یک یکی ما من تو او شما ایشان آنها اینها خود خویش است هست نیست بود باشد
شد شود کرد کند کنم کنیم کنند می نمی ها های دیگر بسیار خیلی فقط باید نباید شاید وقتی
بی پس اما ولی وای ای را
""".split())


def strip_verb_prefix(word: str) -> str:
    """«میترسیم» and «می‌ترسیم» should both match «ترسیم»: drop a leading «نمی»/«می»."""
    if word.startswith("نمی") and len(word) > 5:
        return word[3:]
    if word.startswith("می") and len(word) > 4:
        return word[2:]
    return word


def tokenize(text: str) -> list[str]:
    """Words for keyword search: plain letters, half-spaces split, common words removed."""
    text = plain(text).replace("\u200c", " ").lower()
    words = [strip_verb_prefix(w) for w in re.findall(r"\w+", text)]
    return [w for w in words if len(w) > 1 and w not in STOPWORDS]


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: each list gives 1/(k + rank) to every id in it."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class Retriever:
    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks = {c["chunk_id"]: c for c in map(json.loads, CHUNKS.open(encoding="utf-8"))}
        self.ids = list(self.chunks)

        client = chromadb.PersistentClient(path=str(DB_DIR))
        try:
            self.collection = client.get_collection(collection_name(embedder.model))
        except Exception:
            raise SystemExit(f"No index for {embedder.model}. Check EMBEDDING_BACKEND and "
                             "EMBEDDING_MODEL in .env, or run import_embeddings.py first.")
        # BM25 over location + title + text (titles of Masnavi sections describe the story)
        self.bm25 = BM25Okapi([tokenize(self.chunks[i]["search_text"]) for i in self.ids])

    def vector(self, question: str, n: int = CANDIDATES, query_vector=None) -> list[str]:
        vec = query_vector if query_vector is not None else self.embedder.embed([plain(question)], is_query=True)[0]
        return self.collection.query(query_embeddings=[vec], n_results=n, include=[])["ids"][0]

    def keyword(self, question: str, n: int = CANDIDATES) -> list[str]:
        tokens = tokenize(question)
        if not tokens:
            return []           # e.g. an English question: no Persian words to match
        scores = self.bm25.get_scores(tokens)
        best = sorted(range(len(self.ids)), key=lambda i: scores[i], reverse=True)[:n]
        return [self.ids[i] for i in best if scores[i] > 0]

    def search(self, question: str, k: int = 5, mode: str = "hybrid", query_vector=None) -> list[dict]:
        """Returns the top k chunks, each with 'score' and 'found_by' added."""
        if mode == "rerank":
            pool = self.search(question, k=RERANK_POOL, mode="hybrid", query_vector=query_vector)
            return self.rerank(question, pool)[:k]
        vec_ids = self.vector(question, query_vector=query_vector) if mode in ("vector", "hybrid") else []
        key_ids = self.keyword(question) if mode in ("keyword", "hybrid") else []
        results = []
        for cid, score in rrf([r for r in (vec_ids, key_ids) if r])[:k]:
            found = ("both" if cid in vec_ids and cid in key_ids
                     else "meaning" if cid in vec_ids else "words")
            results.append({**self.chunks[cid], "score": score, "found_by": found})
        return results

    def rerank(self, question: str, results: list[dict]) -> list[dict]:
        """Reorder results by a cross-encoder's judgment of question + passage together."""
        if not results:
            return results
        scores = self._reranker().predict(
            [(plain(question), r["search_text"]) for r in results], batch_size=8)
        for r, s in zip(results, scores):
            r["score"] = float(s)
        return sorted(results, key=lambda r: r["score"], reverse=True)

    def _reranker(self):
        """Load the reranker the first time it is needed (it takes a few seconds)."""
        if not hasattr(self, "_ce"):
            path = os.getenv("RERANKER_MODEL", "models/bge-reranker-v2-m3")
            if not Path(path).exists() and path.startswith(("models", ".", "/")):
                raise SystemExit(f"Reranker not found at {path}. Copy it from Colab, "
                                 "or set RERANKER_MODEL in .env.")
            folder = Path(path)
            if folder.is_dir() and not any(folder.glob("*.safetensors")) and not any(folder.glob("*.bin")):
                raise SystemExit(f"{path} has no model file (model.safetensors, about 2.2 GB). "
                                 "The download was probably incomplete or split into several zips.")
            from sentence_transformers import CrossEncoder
            self._ce = CrossEncoder(path, device="cpu", max_length=512)
            self._ce.model.float()      # 32-bit on CPU, for accuracy
        return self._ce
