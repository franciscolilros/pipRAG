# pipRAG

A local FastAPI application for uploading PDFs, asking questions about their contents,
and receiving answers with citations to source pages. By default, Ollama runs embeddings
and answer generation locally; SQLite stores document state, extracted text, and vectors.

## Requirements and setup

Requires Python 3.11 or later and [Ollama](https://ollama.com/download) installed.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Download the default models once:

```powershell
ollama pull embeddinggemma
ollama pull qwen3:4b
```

Keep Ollama running locally, then start pipRAG:

```powershell
python -m uvicorn piprag.main:app --reload
```

The local API documentation is available at `http://127.0.0.1:8000/docs`.

## Workflow

1. `POST /documents` with a multipart `file` whose name ends in `.pdf`. Files over
   10 MB are rejected.
2. The response includes a document ID and `queued` status. Poll `GET /documents/{id}`
   until the status is `ready`, `unqueryable`, or `failed`.
3. `POST /documents/{id}/questions` with `{"question": "..."}` when status is `ready`.
   The answer includes source excerpts with their original page numbers.
4. `GET /documents/{id}/text` returns the extracted text by page.
5. `POST /documents/{id}/retry` retries a failed or unqueryable document.

Documents, the original PDF files, and the SQLite database are kept under
`.piprag-data/` in the current working directory. Do not expose this development service
to the public internet: it has no authentication or per-user data isolation. With the
default Ollama provider, PDFs and questions are sent to the Ollama process on your own
computer, not to an external AI API.

Scanned/image-only pages are not OCR'd. A PDF with no extractable text is marked
`unqueryable`. Embeddings and answer generation use `embeddinggemma` and `qwen3:4b`
by default. Configure the provider and model names in
`.env` using the variables in `.env.example`. `AI_PROVIDER=openai` selects the optional
OpenAI provider and requires a valid `OPENAI_API_KEY`; API usage may incur charges.
Reprocess documents after changing the embedding model so indexed and query vectors use
the same model.

## Tests and lint

```powershell
python -m pytest -q
ruff check src tests
```

The default test suite uses a fake provider or mocked Ollama client and does not download
models, contact an AI service, or require an API key.

To explicitly run a live, local Ollama smoke test after downloading both models:

```powershell
$env:PIPRAG_RUN_OLLAMA_TESTS = "1"
python -m pytest -q tests/test_ollama_integration.py
```
