import time
from pathlib import Path

from fastapi.testclient import TestClient

from piprag.ai import OllamaProvider, OpenAICompatibleProvider
from piprag.config import Settings
from piprag.main import create_app

PDFS_DIR = Path(__file__).parent / "tests_pdfs"


class FakeAIProvider:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), float(text.lower().count("pdf") + 1)] for text in texts]

    def answer(self, question, chunks) -> str:
        assert question
        assert chunks
        return "El documento contiene texto de prueba [p. 1]."


def _wait_for_status(client: TestClient, document_id: str, expected: str) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(f"/documents/{document_id}")
        assert response.status_code == 200
        document = response.json()
        if document["status"] in {"failed", "unqueryable", expected}:
            return document
        time.sleep(0.02)
    raise AssertionError(f"Document did not reach a terminal state: {expected}")


def _make_client(tmp_path: Path) -> TestClient:
    app = create_app(
        Settings(data_directory=tmp_path),
        provider=FakeAIProvider(),
    )
    return TestClient(app)


def test_default_provider_uses_local_ollama(tmp_path):
    app = create_app(Settings(data_directory=tmp_path, ai_provider="ollama"))

    assert isinstance(app.state.provider, OllamaProvider)


def test_openai_compatible_provider_can_be_selected_explicitly(tmp_path):
    app = create_app(
        Settings(
            data_directory=tmp_path,
            ai_provider="openai_compatible",
            ai_api_key="test-key",
            ai_base_url="https://ai.example/v1",
            ai_embedding_model="embed-model",
            ai_chat_model="chat-model",
        )
    )

    assert isinstance(app.state.provider, OpenAICompatibleProvider)


def test_upload_extract_and_answer_with_page_citations(tmp_path):
    pdf_bytes = (PDFS_DIR / "TestPDF.pdf").read_bytes()

    with _make_client(tmp_path) as client:
        response = client.post(
            "/documents",
            files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
        )
        assert response.status_code == 202
        document_id = response.json()["id"]

        document = _wait_for_status(client, document_id, "ready")
        assert document["status"] == "ready", document["error"]

        extracted = client.get(f"/documents/{document_id}/text")
        assert extracted.json()["pages"] == [
            {"page_number": 1, "text": "Test PDF File "}
        ]

        answer = client.post(
            f"/documents/{document_id}/questions",
            json={"question": "What text is in this PDF?"},
        )
        assert answer.status_code == 200
        assert answer.json()["answer"].endswith("[p. 1].")
        assert answer.json()["sources"][0]["page_number"] == 1


def test_pdf_without_extractable_text_is_unqueryable(tmp_path):
    pdf_bytes = (PDFS_DIR / "blank.pdf").read_bytes()

    with _make_client(tmp_path) as client:
        response = client.post(
            "/documents",
            files={"file": ("blank.pdf", pdf_bytes, "application/pdf")},
        )
        document_id = response.json()["id"]
        document = _wait_for_status(client, document_id, "unqueryable")

        assert document["status"] == "unqueryable", document["error"]
        assert client.get(f"/documents/{document_id}/text").json()["pages"] == []
        question = client.post(
            f"/documents/{document_id}/questions",
            json={"question": "What is in this PDF?"},
        )
        assert question.status_code == 409


def test_upload_rejects_files_over_ten_megabytes(tmp_path):
    oversized_pdf = b"%PDF-" + b"x" * (10 * 1024 * 1024)

    with _make_client(tmp_path) as client:
        response = client.post(
            "/documents",
            files={"file": ("large.pdf", oversized_pdf, "application/pdf")},
        )

    assert response.status_code == 413
    assert list((tmp_path / "uploads").iterdir()) == []


def test_upload_rejects_non_pdf_filename(tmp_path):
    with _make_client(tmp_path) as client:
        response = client.post(
            "/documents",
            files={"file": ("notes.txt", b"not a pdf", "text/plain")},
        )

    assert response.status_code == 415


def test_missing_remote_api_key_is_reported_as_a_failed_job(tmp_path):
    app = create_app(
        Settings(data_directory=tmp_path, ai_provider="openai_compatible", ai_api_key=None),
        provider=OpenAICompatibleProvider(
            None,
            "https://api.openai.com/v1",
            "text-embedding-3-small",
            "gpt-6-luna",
        ),
    )
    pdf_bytes = (PDFS_DIR / "TestPDF.pdf").read_bytes()

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
        )
        document_id = response.json()["id"]
        document = _wait_for_status(client, document_id, "failed")

    assert document["status"] == "failed"
    assert "AI_API_KEY" in document["error"]
