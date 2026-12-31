from pathlib import Path

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

defaultModelsPath = Path(__file__).parent.parent / "models"


class IngestionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supportedFormats: set[str] = {".pdf", ".md"}
    chunkSize: int = Field(default=1000, gt=0)
    overlap: int = Field(default=150, ge=0)

    @model_validator(mode="after")
    def validateOverlap(self) -> IngestionConfig:
        if self.overlap >= self.chunkSize:
            raise ValueError("Overlap must be smaller than the chunk size.")
        return self


class GeminiConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[3] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    apiKey: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    )
    model: str = "gemini-3.5-flash-lite"
