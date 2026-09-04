"""
Text chunking module for eval suite and pipeline components.
"""
from typing import List


def chunk_text(text: str, chunk_size: int = 64, chunk_overlap: int = 15) -> List[str]:
    """
    Chunks input text into overlapping segments of approximately chunk_size words/tokens.
    """
    if not text or not text.strip():
        return []
    words = text.strip().split()
    if len(words) <= chunk_size:
        return [text.strip()]

    chunks = []
    step = max(1, chunk_size - chunk_overlap)
    for i in range(0, len(words), step):
        chunk_words = words[i : i + chunk_size]
        if chunk_words:
            chunks.append(" ".join(chunk_words))
        if i + chunk_size >= len(words):
            break
    return chunks
