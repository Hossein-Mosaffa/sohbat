"""Sohbat on Hugging Face Spaces: the agent app, with models called through an API (NanoGPT).

The GPU (ZeroGPU) is used only for search: BGE-M3 embeddings and the reranker, a few seconds per
search. Rumi (the agent), the editor and the fixed pipeline run through the API.

Space settings (the deploy notebook sets them):
    secret    LLM_API_KEY          the NanoGPT key
    variables LLM_BASE_URL         https://nano-gpt.com/api/v1
              AGENT_MODEL, VERIFIER_MODEL, CHAT_MODEL
              MAX_CALLS_PER_DAY    model calls allowed per day for everyone together (cost cap)

Files this app expects next to it (the deploy notebook puts them there):
    sohbat_app.py (the repo's app.py) agent.py verifier.py library.py chat.py retrieval.py
    embedder.py text_utils.py
    data/chunks.jsonl data/embeddings.npy data/embedding_ids.json data/rumi.jsonl
"""

import os

os.environ.setdefault("EMBEDDING_BACKEND", "local")
os.environ.setdefault("EMBEDDING_MODEL", "BAAI/bge-m3")
os.environ.setdefault("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import spaces  # noqa: E402  (must come before anything touches CUDA)

import datetime  # noqa: E402
import json  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from chat import make_client  # noqa: E402
from embedder import make_embedder  # noqa: E402
from retrieval import CANDIDATES, CHUNKS, BM25Okapi, Retriever, plain, tokenize  # noqa: E402

MAX_CALLS_PER_DAY = int(os.getenv("MAX_CALLS_PER_DAY", "1000"))


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---- search: vectors in a plain matrix, embeddings and reranking on the GPU -------------------
INSIDE_GPU = False      # True only inside the GPU worker process


class MatrixRetriever(Retriever):
    """The app's search, with the vectors in a matrix instead of Chroma (8,838 vectors need no
    database, and ZeroGPU runs GPU work in a copied process, where a database client can freeze).
    Any search that needs the models is sent to the GPU."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks = {c["chunk_id"]: c for c in map(json.loads, CHUNKS.open(encoding="utf-8"))}
        self.ids = list(self.chunks)
        info = json.loads(open("data/embedding_ids.json", encoding="utf-8").read())
        self.vector_ids = info["ids"]
        matrix = np.load("data/embeddings.npy").astype(np.float32)
        self.matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        self.bm25 = BM25Okapi([tokenize(self.chunks[i]["search_text"]) for i in self.ids])

    def vector(self, question: str, n: int = CANDIDATES, query_vector=None) -> list[str]:
        vec = query_vector if query_vector is not None else \
            self.embedder.embed([plain(question)], is_query=True)[0]
        scores = self.matrix @ np.asarray(vec, dtype=np.float32)       # cosine similarity
        return [self.vector_ids[i] for i in np.argsort(-scores)[:n]]

    def search(self, question: str, k: int = 5, mode: str = "hybrid", query_vector=None,
               extra_queries: tuple = ()) -> list[dict]:
        if not INSIDE_GPU and mode != "keyword":
            return gpu_search(question, k, mode, tuple(extra_queries))
        return super().search(question, k=k, mode=mode, query_vector=query_vector,
                              extra_queries=extra_queries)


@spaces.GPU(duration=20)
def gpu_search(question: str, k: int, mode: str, extra_queries: tuple) -> list[dict]:
    global INSIDE_GPU
    INSIDE_GPU = True               # the nested searches of a rerank stay here, on the GPU
    try:
        t = time.time()
        results = retriever.search(question, k=k, mode=mode, extra_queries=extra_queries)
        log(f"search {question[:40]!r} ({mode}) took {time.time() - t:.1f}s")
        return results
    finally:
        INSIDE_GPU = False


log("loading search")
retriever = MatrixRetriever(make_embedder())
retriever._reranker()
retriever.embedder.st.to("cuda")
ce = retriever._ce
(ce if isinstance(ce, torch.nn.Module) else ce.model).to("cuda")


# ---- the API client, with a daily cap on model calls (they are paid from your credit) --------
class DailyCap:
    def __init__(self, completions, limit: int):
        self.completions, self.limit = completions, limit
        self.day, self.count, self.lock = None, 0, threading.Lock()

    def create(self, **kwargs):
        with self.lock:
            today = datetime.date.today()
            if today != self.day:
                self.day, self.count = today, 0
            if self.count >= self.limit:
                raise RuntimeError("Sohbat has reached today's limit of conversations. "
                                   "Please come back tomorrow. / سقف گفت‌وگوهای امروز پر شده؛ فردا بیا.")
            self.count += 1
            if self.count % 50 == 0:
                log(f"{self.count} model calls today")
        return self.completions.create(**kwargs)


api = make_client()
client = types.SimpleNamespace(chat=types.SimpleNamespace(
    completions=DailyCap(api.chat.completions, MAX_CALLS_PER_DAY)))

# ---- the app itself: the same page as `uv run app.py` ----------------------------------------
from sohbat_app import CSS, build_demo  # noqa: E402

log(f"ready (cap: {MAX_CALLS_PER_DAY} model calls a day)")
demo = build_demo(retriever, client)
demo.queue(default_concurrency_limit=1)     # one answer at a time: the agent's shelf is shared
demo.launch(css=CSS)
