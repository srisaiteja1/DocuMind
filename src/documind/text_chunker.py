
import re


def clean_text(text: str) -> str:
    """
    Clean extracted text by normalizing whitespace.
    """
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 200,
    overlap: int = 40
) -> list[dict]:
    """
    Divide page text into overlapping word-based chunks.

    Each chunk retains its original page number.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be >= 0 and smaller than chunk size.")

    all_chunks = []
    chunk_id = 1

    for page in pages:

        page_number = page["page_number"]
        text = clean_text(page["text"])

        if not text:
            continue

        words = text.split()
        start = 0

        while start < len(words):

            end = min(start + chunk_size, len(words))

            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            all_chunks.append({
                "chunk_id": chunk_id,
                "page_number": page_number,
                "text": chunk_text,
                "word_count": len(chunk_words)
            })

            chunk_id += 1

            if end == len(words):
                break

            start = end - overlap

    return all_chunks
