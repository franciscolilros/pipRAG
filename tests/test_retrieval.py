import pytest

from piprag.chunking import TextChunk
from piprag.repository import StoredChunk
from piprag.retrieval import retrieve


def test_retrieval_ranks_by_cosine_similarity():
    chunks = [
        StoredChunk(TextChunk("less relevant", 1, 0), [0.0, 1.0]),
        StoredChunk(TextChunk("most relevant", 3, 1), [1.0, 0.0]),
    ]

    results = retrieve([1.0, 0.0], chunks, limit=1)

    assert [result.chunk.text for result in results] == ["most relevant"]


def test_retrieval_rejects_mismatched_vector_dimensions():
    chunks = [StoredChunk(TextChunk("bad vector", 1, 0), [1.0])]

    with pytest.raises(ValueError, match="different dimensions"):
        retrieve([1.0, 0.0], chunks, limit=2)
