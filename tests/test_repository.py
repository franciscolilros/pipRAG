from piprag.repository import Repository


def test_interrupted_processing_is_failed_and_can_be_retried(tmp_path):
    repository = Repository(tmp_path / "documents.sqlite3")
    repository.initialize()
    document = repository.create_document(
        "document-id",
        "source.pdf",
        tmp_path / "source.pdf",
    )

    claimed = repository.claim_next_queued()
    assert claimed is not None
    assert claimed.id == document.id
    assert claimed.status == "processing"

    repository.recover_interrupted()
    failed = repository.get_document(document.id)
    assert failed is not None
    assert failed.status == "failed"

    assert repository.retry(document.id)
    retried = repository.get_document(document.id)
    assert retried is not None
    assert retried.id == document.id
    assert retried.status == "queued"
