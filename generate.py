"""
Phase 3 - Answer Generation
Takes the top retrieved guideline chunks + the user's question, and asks
Gemini to produce a treatment recommendation grounded ONLY in that text
(this is what makes the system "explainable" and "source-controlled",
matching the paper's design goals).
"""

from typing import List
import google.generativeai as genai
import config
from data_prep import Chunk


SYSTEM_PROMPT = """You are a clinical decision-support assistant for breast cancer treatment.
You must answer ONLY using the guideline excerpts provided below. Do not use outside knowledge.

Rules:
1. For each treatment modality asked about, answer clearly: "Recommended" or "Not recommended".
2. Briefly explain why, citing which guideline section supports it.
3. If the provided excerpts do not contain enough information, say so explicitly instead of guessing.
"""


def build_context_block(chunks: List[Chunk]) -> str:
    """Formats retrieved chunks into a labeled context block for the prompt."""
    blocks = []
    for c in chunks:
        blocks.append(f"[Guideline Section: {c.title}]\n{c.text}")
    return "\n\n".join(blocks)


def generate_answer(query: str, retrieved_chunks: List[Chunk]) -> str:
    if not config.GEMINI_API_KEY:
        raise ValueError(
            "No GEMINI_API_KEY set. Run: set GEMINI_API_KEY=your-key-here (Windows) "
            "or export GEMINI_API_KEY=your-key-here (Mac/Linux)"
        )

    genai.configure(api_key=config.GEMINI_API_KEY)
    model = genai.GenerativeModel(
        model_name=config.MODEL_NAMES["gemini"],
        system_instruction=SYSTEM_PROMPT,
    )

    context_block = build_context_block(retrieved_chunks)

    user_message = f"""Guideline excerpts:
{context_block}

---
Patient question: {query}

Provide your recommendation based strictly on the excerpts above."""

    response = model.generate_content(
        user_message,
        generation_config=genai.types.GenerationConfig(
            temperature=0,  # low temperature = less improvisation, more guideline-faithful
            max_output_tokens=500,
        ),
    )

    return response.text


if __name__ == "__main__":
    from indexing import build_index_from_file

    index = build_index_from_file("data/sample_guideline.txt")

    query = "45-year-old patient with triple-negative breast cancer, tumor 3cm, node-negative. Should she receive chemotherapy?"

    # Get top chunks using both search methods (simple merge for now)
    vector_results = index.vector_search(query, config.TOP_K_VECTOR)
    bm25_results = index.bm25_search(query, config.TOP_K_BM25)

    # Simple merge: take unique chunks, prioritizing vector search order
    seen_ids = set()
    merged_chunks = []
    for chunk, score in vector_results + bm25_results:
        if chunk.id not in seen_ids:
            merged_chunks.append(chunk)
            seen_ids.add(chunk.id)
    top_chunks = merged_chunks[: config.TOP_K_FINAL]

    print("Retrieved sections:", [c.title for c in top_chunks])
    print()

    answer = generate_answer(query, top_chunks)
    print("Gemini's answer:\n")
    print(answer)
