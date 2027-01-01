import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from piprag.config import Settings
from piprag.main import create_app

PDFS_DIR = Path(__file__).parent / "tests_pdfs"

pytestmark = pytest.mark.skipif(
    os.getenv("PIPRAG_RUN_OLLAMA_TESTS") != "1",
    reason="Set PIPRAG_RUN_OLLAMA_TESTS=1 to call the local Ollama server",
)


def test_local_ollama_upload_and_question_flow(tmp_path):
    settings = Settings(
        data_directory=tmp_path,
        ai_provider="ollama",
        ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        ollama_embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "embeddinggemma"),
        ollama_response_model=os.getenv("OLLAMA_RESPONSE_MODEL", "qwen3:4b"),
    )
    app = create_app(settings)

    with TestClient(app) as client:
        uploaded = client.post(
            "/documents",
            files={
                "file": (
                    "sample.pdf",
                    (PDFS_DIR / "TestPDF.pdf").read_bytes(),
                    "application/pdf",
                )
            },
        )
        assert uploaded.status_code == 202
        document_id = uploaded.json()["id"]

        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            document = client.get(f"/documents/{document_id}").json()
            if document["status"] in {"ready", "failed", "unqueryable"}:
                break
            time.sleep(0.1)

        assert document["status"] == "ready", document.get("error")

        answer = client.post(
            f"/documents/{document_id}/questions",
            json={"question": "What text appears in this PDF?"},
        )

    assert answer.status_code == 200, answer.text
    result = answer.json()
    assert result["answer"].strip()
    assert result["sources"]
    assert result["sources"][0]["page_number"] == 1
