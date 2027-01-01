from types import SimpleNamespace
from unittest.mock import patch

import pytest

from piprag.ai import (
    ANSWER_INSTRUCTIONS,
    AIProviderError,
    OllamaProvider,
    OpenAICompatibleProvider,
)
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


def test_openai_compatible_provider_sends_embeddings_to_configured_endpoint():
    with patch("piprag.ai.OpenAI") as client_factory:
        client = client_factory.return_value
        client.embeddings.create.return_value = SimpleNamespace(
            data=[
                SimpleNamespace(index=1, embedding=[0.3, 0.4]),
                SimpleNamespace(index=0, embedding=[0.1, 0.2]),
            ]
        )
        provider = OpenAICompatibleProvider(
            api_key="test-key",
            base_url="https://ai.example/v1",
            embedding_model="embed-model",
            chat_model="chat-model",
        )

        assert provider.embed_texts(["first", "second"]) == [
            [0.1, 0.2],
            [0.3, 0.4],
        ]
        client_factory.assert_called_once_with(
            api_key="test-key",
            base_url="https://ai.example/v1",
        )
        client.embeddings.create.assert_called_once_with(
            model="embed-model",
            input=["first", "second"],
        )


def test_openai_compatible_provider_uses_chat_completions_with_pdf_sources():
    with patch("piprag.ai.OpenAI") as client_factory:
        client = client_factory.return_value
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="The answer is supported [p. 3].")
                )
            ]
        )
        provider = OpenAICompatibleProvider(
            api_key="test-key",
            base_url="https://ai.example/v1",
            embedding_model="embed-model",
            chat_model="chat-model",
        )
        chunks = [TextChunk("Relevant excerpt", page_number=3, chunk_index=0)]

        answer = provider.answer("What is the answer?", chunks)

        assert answer == "The answer is supported [p. 3]."
        client.chat.completions.create.assert_called_once_with(
            model="chat-model",
            messages=[
                {"role": "system", "content": ANSWER_INSTRUCTIONS},
                {
                    "role": "user",
                    "content": (
                        "PDF excerpts:\n[Source S1; page 3]\nRelevant excerpt"
                        "\n\nQuestion:\nWhat is the answer?"
                    ),
                },
            ],
            max_completion_tokens=600,
        )


def test_openai_compatible_provider_reports_empty_chat_choices():
    with patch("piprag.ai.OpenAI") as client_factory:
        client_factory.return_value.chat.completions.create.return_value = SimpleNamespace(
            choices=[]
        )
        provider = OpenAICompatibleProvider(
            api_key="test-key",
            base_url="https://ai.example/v1",
            embedding_model="embed-model",
            chat_model="chat-model",
        )

        with pytest.raises(AIProviderError, match="returned no chat choices"):
            provider.answer(
                "What is the answer?",
                [TextChunk("Relevant excerpt", page_number=3, chunk_index=0)],
            )
