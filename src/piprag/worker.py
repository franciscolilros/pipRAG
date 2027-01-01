import asyncio
import logging
from pathlib import Path

from piprag.ai import AIProvider
from piprag.chunking import chunk_pages
from piprag.pdf_extraction import pdf_extraction_reader
from piprag.repository import DocumentRecord, Repository

logger = logging.getLogger(__name__)


class DocumentWorker:
    def __init__(self, repository: Repository, provider: AIProvider) -> None:
        self._repository = repository
        self._provider = provider
        self._stopping = asyncio.Event()

    async def run(self) -> None:
        while not self._stopping.is_set():
            document = self._repository.claim_next_queued()
            if document is None:
                try:
                    await asyncio.wait_for(self._stopping.wait(), timeout=0.5)
                except TimeoutError:
                    pass
                continue
            await asyncio.to_thread(self._process, document)

    def stop(self) -> None:
        self._stopping.set()

    def _process(self, document: DocumentRecord) -> None:
        try:
            pages = pdf_extraction_reader(Path(document.path))
            if not pages:
                self._repository.save_unqueryable(document.id)
                return

            chunks = chunk_pages(pages)
            if not chunks:
                self._repository.save_unqueryable(document.id)
                return

            embeddings = self._provider.embed_texts([chunk.text for chunk in chunks])
            self._repository.save_extracted_content(
                document.id,
                pages,
                chunks,
                embeddings,
            )
        except Exception as exc:
            logger.exception("Document processing failed for %s", document.id)
            self._repository.set_status(
                document.id,
                "failed",
                f"{type(exc).__name__}: {exc}",
            )
