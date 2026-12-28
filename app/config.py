from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings, overridable via environment variables or a .env file."""
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    artifacts_dir: Path = Path("artifacts")
    explain_top_k: int = Field(5, ge=1, le=15)
    log_level: str = "INFO"
