# ruff: noqa: N999

from google import genai

from lantern.config import GeminiConfig
from lantern.exceptions import ConfigurationError, GenerationError
from lantern.ports import Generator


class GeminiGenerator(Generator):
    def __init__(self, config: GeminiConfig | None = None) -> None:
        self.config = config or GeminiConfig()
        if self.config.apiKey is None:
            raise ConfigurationError(
                "Gemini API key is missing. Set GEMINI_API_KEY or GOOGLE_API_KEY in .env."
            )

        try:
            self.client = genai.Client(api_key=self.config.apiKey.get_secret_value())
        except Exception as error:
            raise ConfigurationError("Could not initialize the Gemini client.") from error

    def generate(self, prompt: str) -> str:
        try:
            response = self.client.models.generate_content(
                model=self.config.model,
                contents=prompt,
            )
        except Exception as error:
            detail = str(error) or "No additional details were provided."
            apiKey = self.config.apiKey.get_secret_value()
            if apiKey:
                detail = detail.replace(apiKey, "[redacted]")
            raise GenerationError(
                f"Gemini request failed ({type(error).__name__}): {detail}"
            ) from error

        answer = response.text
        if not answer or not answer.strip():
            raise GenerationError("Gemini returned an empty answer.")
        return answer.strip()
