import pytest

from piprag.chunking import TextChunk, chunk_pages


def test_empty_and_whitespace_pages_produce_no_chunks():
    assert chunk_pages([(1, ""), (2, " \n\t")]) == []


def test_short_text_is_one_chunk_with_its_source_page():
    assert chunk_pages([(4, "A short passage")]) == [
        TextChunk(text="A short passage", page_number=4, chunk_index=0)
    ]


def test_long_text_respects_size_and_overlaps_without_losing_page_number():
    text = "abcdefghij" * 4

    chunks = chunk_pages([(7, text)], chunk_size=12, overlap=3)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 12 for chunk in chunks)
    assert all(chunk.page_number == 7 for chunk in chunks)
    assert all(chunk.chunk_index == index for index, chunk in enumerate(chunks))
    assert all(
        previous.text[-3:] == current.text[:3]
        for previous, current in zip(chunks, chunks[1:])
    )
    assert chunks[0].text + "".join(chunk.text[3:] for chunk in chunks[1:]) == text


def test_chunk_indexes_continue_across_pages():
    chunks = chunk_pages([(1, "first"), (3, "third")])

    assert [(chunk.page_number, chunk.chunk_index) for chunk in chunks] == [(1, 0), (3, 1)]


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_invalid_chunk_configuration_is_rejected(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([(1, "text")], chunk_size=chunk_size, overlap=overlap)
