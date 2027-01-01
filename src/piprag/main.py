import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import AsyncGenerator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status

from piprag.ai import AIProvider, AIProviderError, OllamaProvider, OpenAICompatibleProvider
from piprag.config import Settings
from piprag.models import (
    AnswerResponse,
    DocumentResponse,
    DocumentTextResponse,
    PageText,
    QuestionRequest,
    SourceResponse,
)
from piprag.repository import DocumentRecord, Repository
from piprag.retrieval import retrieve
from piprag.worker import DocumentWorker

logger = logging.getLogger(__name__)


def _create_ai_provider(settings: Settings) -> AIProvider:
    if settings.ai_provider == "ollama":
        return OllamaProvider(
            host=settings.ollama_host,
            embedding_model=settings.ollama_embedding_model,
            response_model=settings.ollama_response_model,
        )

    return OpenAICompatibleProvider(
        api_key=settings.ai_api_key.get_secret_value() if settings.ai_api_key else None,
        base_url=settings.ai_base_url,
        embedding_model=settings.ai_embedding_model,
        chat_model=settings.ai_chat_model,
    )


def _document_response(document: DocumentRecord) -> DocumentResponse:
    return DocumentResponse(
        id=document.id,
        filename=document.filename,
        status=document.status,
        error=document.error,
        created_at=datetime.fromisoformat(document.created_at),
        updated_at=datetime.fromisoformat(document.updated_at),
    )


def create_app(
    settings: Settings | None = None,
    provider: AIProvider | None = None,
) -> FastAPI:
    app_settings = settings or Settings()
    ai_provider = provider if provider is not None else _create_ai_provider(app_settings)
    repository = Repository(app_settings.data_directory / "piprag.sqlite3")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
        app_settings.data_directory.mkdir(parents=True, exist_ok=True)
        repository.initialize()
        repository.recover_interrupted()
        worker = DocumentWorker(repository, ai_provider)
        worker_task = asyncio.create_task(worker.run())
        try:
            yield
        finally:
            worker.stop()
            await worker_task

    app = FastAPI(title="pipRAG", version="0.1.0", lifespan=lifespan)
    app.state.settings = app_settings
    app.state.repository = repository
    app.state.provider = ai_provider

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/documents",
        response_model=DocumentResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def upload_document(
        file: UploadFile = File(...),
    ) -> DocumentResponse:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=415, detail="Upload a file with a .pdf extension")

        filename = file.filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1]
        document_id = str(uuid.uuid4())
        upload_directory = app_settings.data_directory / "uploads"
        upload_directory.mkdir(parents=True, exist_ok=True)
        pdf_path = upload_directory / f"{document_id}.pdf"
        total_bytes = 0
        try:
            with pdf_path.open("xb") as destination:
                while contents := await file.read(1024 * 1024):
                    total_bytes += len(contents)
                    if total_bytes > app_settings.max_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail="PDF exceeds the 10 MB upload limit",
                        )
                    destination.write(contents)
            if total_bytes == 0:
                raise HTTPException(status_code=400, detail="Uploaded PDF is empty")
            document = repository.create_document(document_id, filename, pdf_path)
        except Exception:
            pdf_path.unlink(missing_ok=True)
            raise
        finally:
            await file.close()
        return _document_response(document)

    @app.get("/documents", response_model=list[DocumentResponse])
    def list_documents(request: Request) -> list[DocumentResponse]:
        return [
            _document_response(document)
            for document in request.app.state.repository.list_documents()
        ]

    @app.get("/documents/{document_id}", response_model=DocumentResponse)
    def get_document(document_id: str, request: Request) -> DocumentResponse:
        document = request.app.state.repository.get_document(document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found")
        return _document_response(document)

    @app.post("/documents/{document_id}/retry", response_model=DocumentResponse)
    def retry_document(document_id: str, request: Request) -> DocumentResponse:
        repo: Repository = request.app.state.repository
        document = repo.get_document(document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found")
        if not repo.retry(document_id):
            raise HTTPException(
                status_code=409,
                detail="Only failed or unqueryable documents can be retried",
            )
        retried = repo.get_document(document_id)
        if retried is None:
            raise RuntimeError("Retried document could not be read back")
        return _document_response(retried)

    @app.get("/documents/{document_id}/text", response_model=DocumentTextResponse)
    def get_document_text(document_id: str, request: Request) -> DocumentTextResponse:
        repo: Repository = request.app.state.repository
        document = repo.get_document(document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found")
        if document.status not in {"ready", "unqueryable"}:
            raise HTTPException(status_code=409, detail="Document text is not available yet")
        return DocumentTextResponse(
            document_id=document_id,
            pages=[
                PageText(page_number=page_number, text=text)
                for page_number, text in repo.get_pages(document_id)
            ],
        )

    @app.post("/documents/{document_id}/questions", response_model=AnswerResponse)
    async def ask_question(
        document_id: str,
        body: QuestionRequest,
        request: Request,
    ) -> AnswerResponse:
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Question must not be blank")

        repo: Repository = request.app.state.repository
        document = repo.get_document(document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found")
        if document.status == "unqueryable":
            raise HTTPException(status_code=409, detail="Document has no readable text")
        if document.status != "ready":
            raise HTTPException(
                status_code=409,
                detail=f"Document is not ready for questions (status: {document.status})",
            )

        ai: AIProvider = request.app.state.provider
        try:
            query_embeddings = await asyncio.to_thread(ai.embed_texts, [question])
            if len(query_embeddings) != 1:
                raise RuntimeError("AI provider returned an invalid question embedding")
            query_embedding = query_embeddings[0]
            matches = retrieve(
                query_embedding,
                repo.get_chunks(document_id),
                app_settings.retrieval_limit,
            )
            if not matches:
                raise HTTPException(status_code=404, detail="No relevant passages were found")
            answer = await asyncio.to_thread(
                ai.answer,
                question,
                [match.chunk for match in matches],
            )
        except AIProviderError as exc:
            logger.exception("AI provider request failed while answering a question")
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=500, detail="Stored document data is invalid") from exc

        return AnswerResponse(
            answer=answer,
            sources=[
                SourceResponse(
                    page_number=match.chunk.page_number,
                    chunk_index=match.chunk.chunk_index,
                    text=match.chunk.text,
                )
                for match in matches
            ],
        )

    return app


app = create_app()
