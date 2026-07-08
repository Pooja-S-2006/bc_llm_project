"""
Central configuration for the BC-LLM RAG pipeline.

Set your provider and API key via environment variables (recommended)
or edit the defaults below directly.

Supported providers: "claude", "openai", "gemini"
"""

import os

# ---- Choose your LLM provider here ----
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini")  # "claude" | "openai" | "gemini"

# ---- API keys (set these as environment variables, don't hardcode secrets) ----
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# ---- Model names per provider ----
MODEL_NAMES = {
    "claude": "claude-sonnet-4-6",
    "openai": "gpt-4o",
    "gemini": "gemini-2.5-flash",  # free-tier friendly model
}

# ---- Embedding model (local, free, runs on CPU) ----
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# ---- Retrieval settings ----
TOP_K_VECTOR = 4      # chunks retrieved by embedding similarity
TOP_K_BM25 = 4         # chunks retrieved by BM25 keyword search
TOP_K_FINAL = 2        # chunks kept after reranking, passed to the LLM

# ---- Chunking settings ----
CHUNK_MIN_LENGTH = 20   # skip near-empty chunks
