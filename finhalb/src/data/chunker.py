from typing import List, Dict

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict]:
    """Chunk `text` into overlapping chunks with metadata.

    Returns list of dicts: {'text':..., 'start':..., 'end':...}
    """
    chunks = []
    start = 0
    length = len(text)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end]
        chunks.append({"text": chunk, "start": start, "end": end})
        if end == length:
            break
        start = max(end - overlap, end - chunk_size)
    return chunks
