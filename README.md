# pipRAG

**A small, local-first PDF question-answering API built with FastAPI and RAG.**

I started pipRAG as a short project to explore software design and the engineering
practices behind real-world applications. Built in under a week, it did exactly what I
hoped: it taught me how to divide a codebase into clear responsibilities and how a
maintainable project can be structured.

Building it also gave me a hands-on introduction to AI and machine learning. A RAG
pipeline turns text into embeddings, compares vectors to find relevant passages, and
uses a language model to draft an answer from those passages. Seeing these pieces work
together was a surprisingly valuable way to learn software-engineering fundamentals and
practical lessons that are not always taught explicitly.

## What it does

1. Accepts PDF files up to 10 MiB.
2. Extracts text and keeps the original page numbers.
3. Splits the text into smaller passages and creates embeddings.
4. Finds passages related to a question and asks an AI model to answer from them.
5. Returns the answer together with its source passages and page numbers.

Scanned pages are not processed with OCR. A PDF with no extractable text is marked as
not queryable instead of being treated as if it had been read.

## Run locally with Ollama

You need Python 3.11 or later. To use local AI models, install
[Ollama](https://ollama.com/download) as well.

From the project directory, create the Python environment and install pipRAG:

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

Make sure Ollama is running, then start the API:

```powershell
python -m uvicorn piprag.main:app --reload
```

Open `http://127.0.0.1:8000/docs` to try the endpoints in FastAPI's interactive API
documentation.

## Use another AI service

The default provider is local Ollama. To use a remote service, configure `.env` with:

- `AI_PROVIDER=openai_compatible`
- `AI_BASE_URL`: the service's OpenAI-compatible API base URL
- `AI_API_KEY`: your private API key
- `AI_EMBEDDING_MODEL` and `AI_CHAT_MODEL`: model names supported by that service

The service must support both embeddings and chat completions. A key alone cannot make
an API with a different format compatible. Remote API usage may cost money, and extracted
PDF text and questions are sent to that service. Keep `.env` private; it is excluded from
Git.

## Try the API

1. Use `POST /documents` in `/docs` and upload a PDF.
2. Copy the returned document ID.
3. Check `GET /documents/{id}` until its status is `ready`.
4. Use `POST /documents/{id}/questions` with a question, for example
   `{"question": "What is the document about?"}`.
5. Read the answer and source pages in the response.

Other useful endpoints:

- `GET /documents`: list uploaded documents.
- `GET /documents/{id}/text`: view extracted text by page.
- `POST /documents/{id}/retry`: retry a failed or unqueryable document.
- `GET /health`: check that the API is running.

Documents, extracted text, and embeddings are stored locally under `.piprag-data/`.
The original PDF remains local; with a remote AI provider, extracted text and questions
leave the machine. This learning project has no login or per-user data separation, so do
not expose it publicly.

## Run the checks

The normal tests use fake or mocked AI providers, so they do not need an API key, model
downloads, or internet access:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check src tests
```

To run the optional end-to-end test against your local Ollama models:

```powershell
$env:PIPRAG_RUN_OLLAMA_TESTS = "1"
.\.venv\Scripts\python.exe -m pytest -q tests\test_ollama_integration.py
```

## Current limits

- No web user interface, login, OCR, document deletion, or conversation history.
- Text is split by character count; chunk size and overlap are initial values.
- Search compares embeddings directly in SQLite and is intended for a small project.
- Citations are requested from the model and source passages are returned, but the
  generated answer's citations are not automatically fact-checked.
