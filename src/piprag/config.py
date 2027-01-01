from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    ai_provider: Literal["ollama", "openai"] = "ollama"
    ollama_host: str = "http://localhost:11434"
    ollama_embedding_model: str = "embeddinggemma"
    ollama_response_model: str = "qwen3:4b"
    openai_api_key: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"
    openai_response_model: str = "gpt-6-luna"
    data_directory: Path = Path(".piprag-data")
    max_upload_bytes: int = 10 * 1024 * 1024
    retrieval_limit: int = 5
