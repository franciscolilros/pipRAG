import math

from piprag.repository import StoredChunk


def retrieve(
    query_embedding: list[float],
    chunks: list[StoredChunk],
    limit: int,
) -> list[StoredChunk]:
    if limit < 1:
        raise ValueError("limit must be greater than zero")

    ranked = []
    query_norm = math.sqrt(sum(value * value for value in query_embedding))
    if query_norm == 0:
        raise ValueError("query embedding cannot be a zero vector")

    for stored in chunks:
        if len(stored.embedding) != len(query_embedding):
            raise ValueError("Stored and query embeddings have different dimensions")
        chunk_norm = math.sqrt(sum(value * value for value in stored.embedding))
        if chunk_norm == 0:
            continue
        similarity = sum(
            query_value * chunk_value
            for query_value, chunk_value in zip(query_embedding, stored.embedding, strict=True)
        ) / (query_norm * chunk_norm)
        ranked.append((similarity, stored.chunk.chunk_index, stored))

    ranked.sort(key=lambda result: (-result[0], result[1]))
    return [result[2] for result in ranked[:limit]]
