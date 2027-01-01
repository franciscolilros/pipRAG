from dataclasses import dataclass

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150


@dataclass(frozen=True)
class TextChunk:
    text: str
    page_number: int
    chunk_index: int


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    chunks = []
    for page_number, page_text in pages:
        if page_number < 1:
            raise ValueError("page_number must be 1 or greater")
        if not page_text or not page_text.strip():
            continue

        start = 0
        while start < len(page_text):
            end = min(start + chunk_size, len(page_text))
            chunks.append(
                TextChunk(
                    text=page_text[start:end],
                    page_number=page_number,
                    chunk_index=len(chunks),
                )
            )
            if end == len(page_text):
                break
            start = end - overlap

    return chunks