from types import SimpleNamespace
from unittest.mock import patch

from piprag.ai import ANSWER_INSTRUCTIONS, OllamaProvider
from piprag.chunking import TextChunk


def test_ollama_provider_returns_embeddings_in_input_order():
    with patch("piprag.ai.Client") as client_factory:
        client = client_factory.return_value
        client.embed.return_value = SimpleNamespace(
            embeddings=[[0.1, 0.2], [0.3, 0.4]]
        )
        provider = OllamaProvider(
            host="http://localhost:11434",
            embedding_model="embeddinggemma",
            response_model="qwen3:4b",
        )

        assert provider.embed_texts(["first", "second"]) == [
            [0.1, 0.2],
            [0.3, 0.4],
        ]
        client.embed.assert_called_once_with(
            model="embeddinggemma",
            input=["first", "second"],
        )


def test_ollama_provider_answers_with_pdf_context_and_page_citation_prompt():
    with patch("piprag.ai.Client") as client_factory:
        client = client_factory.return_value
        client.chat.return_value = SimpleNamespace(
            message=SimpleNamespace(content="The fact is on page one [p. 1].")
        )
        provider = OllamaProvider(
            host="http://localhost:11434",
            embedding_model="embeddinggemma",
            response_model="qwen3:4b",
        )
        chunks = [TextChunk("PDF source text", page_number=1, chunk_index=0)]

        answer = provider.answer("What does the PDF say?", chunks)

        assert answer == "The fact is on page one [p. 1]."
        call = client.chat.call_args.kwargs
        assert call["model"] == "qwen3:4b"
        assert call["messages"][0] == {
            "role": "system",
            "content": ANSWER_INSTRUCTIONS,
        }
        assert "PDF source text" in call["messages"][1]["content"]
        assert "[Source S1; page 1]" in call["messages"][1]["content"]
        assert call["options"] == {"num_predict": 1200}


def test_ollama_provider_does_not_call_service_for_empty_embeddings():
    with patch("piprag.ai.Client") as client_factory:
        provider = OllamaProvider(
            host="http://localhost:11434",
            embedding_model="embeddinggemma",
            response_model="qwen3:4b",
        )

        assert provider.embed_texts([]) == []
        client_factory.return_value.embed.assert_not_called()
