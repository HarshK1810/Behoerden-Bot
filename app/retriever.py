import json
import pathlib
import re

import chromadb
from rank_bm25 import BM25Okapi               #keyword search algorithm
from sentence_transformers import CrossEncoder, SentenceTransformer                   #crossencoder model for reranking of results found

EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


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

#holds model, database, chunks and search functions
class Retriever:
    def __init__(self, data_dir="data"):                          #used for creating "self.something" objects and saving in data folder
        self.embedder = SentenceTransformer(EMBED_MODEL)          #loads embedding and reranker model
        self.reranker = CrossEncoder(RERANK_MODEL)
        self.col = chromadb.PersistentClient(path=f"{data_dir}/chroma").get_collection("docs")
        path = pathlib.Path(data_dir) / "chunks.jsonl"            #loads all the chunks into a list
        self.chunks = [json.loads(l) for l in path.open(encoding="utf-8")]
        self.by_id = {c["id"]: c for c in self.chunks}            #builds dictionary to search chunks by their ID's
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])          #here every chunk is tokenized and BM25 counts which chunks has appeared where and how many times

    def dense(self, query, n=20):                                          #turns every text of query into vectors
        q = self.embedder.encode(query, normalize_embeddings=True).tolist()
        res = self.col.query(query_embeddings=[q], n_results=n)            #asks chroma for n=20 closest chunks that match the query
        return res["ids"][0]

    def keyword(self, query, n=20):                                        #this gives scores for how well a chunk matches a word from a word in the query 
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]      #sorts the scores in an order and gives them positions
        return [self.chunks[i]["id"] for i in top if scores[i] > 0]

    @staticmethod                                  #means this function doesn't use self
    def rrf(*rankings, k=60):                                               #Reciprocal Rank Fusion
        """Reciprocal rank fusion: merge ranked lists without tuning weights."""
        score = {}
        for ranking in rankings:
            for rank, doc_id in enumerate(ranking):
                score[doc_id] = score.get(doc_id, 0) + 1 / (k + rank + 1)           #checks the chunk's points or scores so far for both search techniques
        return sorted(score, key=score.get, reverse=True)

    def search(self, query, k=5, mode="hybrid_rerank"):                           #runs when we enter a query and if gives the query to the Retriever class so that it runs the whole thing
        """mode: 'dense' | 'hybrid' | 'hybrid_rerank' (used in Step 8)."""
        if mode == "dense":                                                       #this states to use vector search only
            ids = self.dense(query)                                               #"hybrid" and "hybrid_rerank" runs both searches and merges them
        else:
            ids = self.rrf(self.dense(query), self.keyword(query))
        candidates = [self.by_id[i] for i in ids[:20]]
        if mode == "hybrid_rerank" and candidates:
            scores = self.reranker.predict([(query, c["text"]) for c in candidates])
            candidates = [c for _, c in sorted(zip(scores, candidates),           #pairs each chunk with its score
                                               key=lambda x: x[0], reverse=True)] #ranks the pairs by scores
        return candidates[:k]