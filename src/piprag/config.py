from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    ai_provider: Literal["ollama", "openai_compatible"] = "ollama"
    ollama_host: str = "http://localhost:11434"
    ollama_embedding_model: str = "embeddinggemma"
    ollama_response_model: str = "qwen3:4b"
    ai_base_url: str = "https://api.openai.com/v1"
    ai_api_key: SecretStr | None = None
    ai_embedding_model: str = "text-embedding-3-small"
    ai_chat_model: str = "gpt-6-luna"
    data_directory: Path = Path(".piprag-data")
    max_upload_bytes: int = 10 * 1024 * 1024
    retrieval_limit: int = 5
