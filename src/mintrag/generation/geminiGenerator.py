# ruff: noqa: N999

from google import genai
from google.genai import errors as genaiErrors

from mintrag.config import GeminiConfig
from mintrag.exceptions import ConfigurationError, GenerationError
from mintrag.ports import Generator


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
            api_key = self.config.apiKey

            if api_key is None:
                raise ConfigurationError(
                    "Gemini API key is missing. Set GEMINI_API_KEY or GOOGLE_API_KEY in .env."
                ) from error

            api_key_value = api_key.get_secret_value()

            if api_key_value:
                detail = detail.replace(api_key_value, "[redacted]")
            raise GenerationError(
                f"Gemini request failed ({type(error).__name__}): {detail}"
            ) from error

        answer = response.text
        if not answer or not answer.strip():
            raise GenerationError("Gemini returned an empty answer.")
        return answer.strip()
