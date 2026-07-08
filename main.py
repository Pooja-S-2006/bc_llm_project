"""
main.py - Run this file to chat with your guideline-based assistant.

Usage:
    python main.py
"""

import config
from indexing import build_index_from_file
from generate import generate_answer


def get_top_chunks(index, query: str):
    vector_results = index.vector_search(query, config.TOP_K_VECTOR)
    bm25_results = index.bm25_search(query, config.TOP_K_BM25)

    seen_ids = set()
    merged = []
    for chunk, score in vector_results + bm25_results:
        if chunk.id not in seen_ids:
            merged.append(chunk)
            seen_ids.add(chunk.id)
    return merged[: config.TOP_K_FINAL]


def main():
    print("Loading guideline and building index...")
    index = build_index_from_file("data/sample_guideline.txt")
    print("Ready! Ask a question about breast cancer treatment (or type 'quit').\n")

    while True:
        query = input("Question: ").strip()
        if query.lower() in ("quit", "exit"):
            break
        if not query:
            continue

        top_chunks = get_top_chunks(index, query)
        print(f"\n(Retrieved sections: {[c.title for c in top_chunks]})\n")

        answer = generate_answer(query, top_chunks)
        print(f"Answer:\n{answer}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()
