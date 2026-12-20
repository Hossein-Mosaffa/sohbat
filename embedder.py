"""Turns text into vectors (embeddings). Shared by build_index.py and search.py.

Choose the backend in .env:
    EMBEDDING_BACKEND=openrouter   (default) openai/text-embedding-3-small via OpenRouter
    EMBEDDING_BACKEND=local        a sentence-transformers model on your own CPU
                                   EMBEDDING_MODEL can be a Hugging Face name or a local folder,
                                   e.g. EMBEDDING_MODEL=models/bge-m3 (copied from Colab)
"""

import os

from dotenv import load_dotenv

load_dotenv()

BATCH = 64


class OpenRouterEmbedder:
    def __init__(self):
        from openai import OpenAI
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit("OPENROUTER_API_KEY is missing. Add it to the .env file.")
        self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)
        self.model = os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")

    def embed(self, texts, is_query=False):
        vectors = []
        for i in range(0, len(texts), BATCH):
            resp = self.client.embeddings.create(model=self.model, input=texts[i:i + BATCH])
            vectors += [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
        return vectors


class LocalEmbedder:
    def __init__(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise SystemExit("For local embeddings, first run: uv add sentence-transformers")
        self.model = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"     # GPU on Colab, CPU at home
        self.st = SentenceTransformer(self.model, device=device)
        # A model saved in 16-bit (as Colab does for speed) loses precision on a CPU,
        # which changes the question vectors. Always compute in normal 32-bit.
        self.st.float()

    def embed(self, texts, is_query=False):
        # E5 models were trained with these prefixes and work noticeably worse without them.
        prefix = "query: " if is_query else "passage: "
        if "e5" in self.model.lower():
            texts = [prefix + t for t in texts]
        return self.st.encode(texts, batch_size=BATCH, normalize_embeddings=True).tolist()


def make_embedder():
    backend = os.getenv("EMBEDDING_BACKEND", "openrouter").lower()
    if backend == "local":
        return LocalEmbedder()
    if backend == "openrouter":
        return OpenRouterEmbedder()
    raise SystemExit("EMBEDDING_BACKEND must be 'openrouter' or 'local'")


def collection_name(model: str) -> str:
    """One collection per embedding model: vectors from different models can't be mixed.

    Only the last part of the name is used, so "BAAI/bge-m3" on Colab and the local
    folder "models/bge-m3" point to the same collection.
    """
    last = model.rstrip("/\\").replace("\\", "/").split("/")[-1]
    slug = "".join(ch if ch.isalnum() else "-" for ch in last).strip("-").lower()
    return f"rumi-{slug}"[:63]
