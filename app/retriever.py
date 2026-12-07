import json
import os
import pathlib
import re

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

# Settings can be changed with environment variables, so the same code runs
# locally (big models, saved index) and online (small models, index built at startup).
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
USE_RERANKER = os.getenv("USE_RERANKER", "1") == "1"
INDEX_MODE = os.getenv("INDEX_MODE", "disk")  # "disk" = data/chroma from index.py, "memory" = build at startup

STOPWORDS = {
    # English
    "the", "a", "an", "and", "or", "to", "of", "in", "for", "on", "is", "are", "do", "does",
    "i", "my", "me", "you", "your", "can", "how", "what", "when", "where", "which", "who",
    "need", "have", "has", "with", "be", "it", "at", "as", "by", "from", "this", "that", "if",
    # German
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "und", "oder",
    "zu", "im", "für", "von", "mit", "ist", "sind", "ich", "mein", "meine", "wie", "was",
    "wann", "wo", "welche", "brauche", "habe", "hat", "auf", "bei", "es", "sie", "du", "kann",
}


def tokenize(text: str):
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


def prefix(kind: str) -> str:
    """E5 models expect 'query: ' before questions and 'passage: ' before documents."""
    return f"{kind}: " if "e5" in EMBED_MODEL.lower() else ""


class Retriever:
    def __init__(self, data_dir="data"):
        data_dir = pathlib.Path(data_dir)
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL) if USE_RERANKER else None
        path = data_dir / "chunks.jsonl"
        self.chunks = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
        self.by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        if INDEX_MODE == "memory":
            self.col = self._build_memory_index()
        else:
            self.col = chromadb.PersistentClient(path=str(data_dir / "chroma")).get_collection("docs")

    def _build_memory_index(self):
        """Embed all chunks now and keep the index in memory (used online)."""
        texts = [prefix("passage") + c["text"] for c in self.chunks]
        embeddings = self.embedder.encode(texts, batch_size=16, normalize_embeddings=True)
        col = chromadb.EphemeralClient().get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
        B = 500
        for i in range(0, len(self.chunks), B):
            batch = self.chunks[i:i + B]
            col.upsert(ids=[c["id"] for c in batch], embeddings=embeddings[i:i + B].tolist())
        return col

    def dense(self, query, n=20):
        q = self.embedder.encode(prefix("query") + query, normalize_embeddings=True).tolist()
        res = self.col.query(query_embeddings=[q], n_results=min(n, len(self.chunks)))
        return res["ids"][0]

    def keyword(self, query, n=20):
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        return [self.chunks[i]["id"] for i in top if scores[i] > 0]

    @staticmethod
    def rrf(*rankings, k=60):
        """Reciprocal rank fusion: merge ranked lists without tuning weights."""
        score = {}
        for ranking in rankings:
            for rank, doc_id in enumerate(ranking):
                score[doc_id] = score.get(doc_id, 0) + 1 / (k + rank + 1)
        return sorted(score, key=score.get, reverse=True)

    def search(self, query, k=5, mode="hybrid_rerank"):
        """mode: 'dense' | 'hybrid' | 'hybrid_rerank'."""
        if mode == "dense":
            ids = self.dense(query)
        else:
            ids = self.rrf(self.dense(query), self.keyword(query))
        candidates = [self.by_id[i] for i in ids[:20]]
        if mode == "hybrid_rerank" and candidates and self.reranker is not None:
            scores = self.reranker.predict([(query, c["text"]) for c in candidates])
            candidates = [c for _, c in sorted(zip(scores, candidates),
                                               key=lambda x: x[0], reverse=True)]
        return candidates[:k]