# pipRAG

A learning project for building a FastAPI API that lets users upload a PDF, ask questions
about its contents, and receive answers with citations to the source pages.

## Initial scope

The first workflow to be designed is:

1. Receive a PDF.
2. Extract its text while preserving page numbers.
3. Split the text into retrievable chunks linked to their source pages.
4. Retrieve the context relevant to a question.
5. Generate an answer that identifies its sources.

The choice of model provider and vector store is deferred until the basic workflow has
been designed and validated.

## Local setup

Requires Python 3.11 or later. Create and activate a virtual environment, install the
project and its development dependencies, and run the tools defined in `pyproject.toml`.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

The application and tests have not been implemented yet; this repository currently
contains only the initial project configuration.
