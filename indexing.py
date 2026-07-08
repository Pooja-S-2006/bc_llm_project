"""
Phase 2 - Dual Retrieval Indexing
Builds two parallel indexes over the guideline chunks, mirroring Fig. 2 of the
BC-SLM paper:
  1. A vector index (embeddings + cosine similarity via FAISS)
  2. A BM25 keyword index (rank_bm25)

Both indexes are queried at retrieval time and their results are merged.
"""

from typing import List, Tuple
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config
from data_prep import Chunk, load_and_chunk


class DualIndex:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.embedding_model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)

        # ---- Build vector index ----
        texts = [c.text for c in chunks]
        embeddings = self.embedding_model.encode(texts, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype="float32")
        dim = embeddings.shape[1]
        self.vector_index = faiss.IndexFlatIP(dim)  # inner product == cosine (normalized vectors)
        self.vector_index.add(embeddings)

        # ---- Build BM25 index ----
        tokenized_corpus = [c.text.lower().split() for c in chunks]
        self.bm25_index = BM25Okapi(tokenized_corpus)

    def vector_search(self, query: str, k: int) -> List[Tuple[Chunk, float]]:
        q_emb = self.embedding_model.encode([query], normalize_embeddings=True)
        q_emb = np.array(q_emb, dtype="float32")
        scores, indices = self.vector_index.search(q_emb, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    def bm25_search(self, query: str, k: int) -> List[Tuple[Chunk, float]]:
        tokenized_query = query.lower().split()
        scores = self.bm25_index.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in top_indices]


def build_index_from_file(filepath: str) -> DualIndex:
    chunks = load_and_chunk(filepath)
    return DualIndex(chunks)


if __name__ == "__main__":
    index = build_index_from_file("data/sample_guideline.txt")

    test_query = "Should this patient receive chemotherapy?"
    print(f"Query: {test_query}\n")

    print("-- Vector search results --")
    for chunk, score in index.vector_search(test_query, config.TOP_K_VECTOR):
        print(f"[{chunk.id}] {chunk.title} (score={score:.3f})")

    print("\n-- BM25 search results --")
    for chunk, score in index.bm25_search(test_query, config.TOP_K_BM25):
        print(f"[{chunk.id}] {chunk.title} (score={score:.3f})")
