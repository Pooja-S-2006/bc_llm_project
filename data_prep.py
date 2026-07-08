"""
Phase 1 - Data Preparation
Loads a guideline document and splits it into semantically meaningful chunks
(one chunk per [SECTION ...] block in the sample file).

Swap `load_and_chunk` internals to handle PDF/XML/etc. for your real document -
for PDFs, use pdfplumber or the pdf-reading pipeline first to get plain text.
"""

import re
from dataclasses import dataclass
from typing import List
import config


@dataclass
class Chunk:
    id: int
    title: str
    text: str


def load_and_chunk(filepath: str) -> List[Chunk]:
    with open(filepath, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # Split on [SECTION ...] headers - adapt this regex to your document's structure
    pattern = r"\[SECTION \d+: (.*?)\]"
    parts = re.split(pattern, raw_text)

    chunks = []
    chunk_id = 0
    # parts alternates: [preamble, title1, body1, title2, body2, ...]
    for i in range(1, len(parts), 2):
        title = parts[i].strip()
        body = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if len(body) >= config.CHUNK_MIN_LENGTH:
            chunks.append(Chunk(id=chunk_id, title=title, text=body))
            chunk_id += 1

    return chunks


if __name__ == "__main__":
    chunks = load_and_chunk("data/sample_guideline.txt")
    print(f"Loaded {len(chunks)} chunks:\n")
    for c in chunks:
        print(f"[{c.id}] {c.title} ({len(c.text)} chars)")
        print(f"  {c.text[:100]}...\n")
