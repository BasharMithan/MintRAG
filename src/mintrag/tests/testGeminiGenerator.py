import pytest
from pydantic import SecretStr

from mintrag.config import GeminiConfig
from mintrag.exceptions import ConfigurationError, GenerationError
from mintrag.generation.geminiGenerator import GeminiGenerator


def test_gemini_config_accepts_supported_environment_key_names(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    config = GeminiConfig(_env_file=None)

    assert config.apiKey == SecretStr("test-key")


def test_gemini_config_uses_available_default_model() -> None:
    assert GeminiConfig(_env_file=None).model == "gemini-3.5-flash-lite"


def test_generator_reports_missing_api_key(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(ConfigurationError, match="API key is missing"):
        GeminiGenerator(GeminiConfig(_env_file=None))


def test_generator_calls_configured_gemini_model(monkeypatch) -> None:
    class FakeResponse:
        text = "Generated answer."

    class FakeModels:
        def __init__(self) -> None:
            self.request: dict[str, str] = {}

        def generate_content(self, **request: str) -> FakeResponse:
            self.request = request
            return FakeResponse()

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.models = FakeModels()

    monkeypatch.setattr("mintrag.generation.geminiGenerator.genai.Client", FakeClient)
    config = GeminiConfig(_env_file=None, GEMINI_API_KEY="test-key", model="gemini-test")
    generator = GeminiGenerator(config)

    assert generator.generate("prompt") == "Generated answer."
    assert generator.client.models.request == {
        "model": "gemini-test",
        "contents": "prompt",
    }


def test_generator_rejects_empty_model_response(monkeypatch) -> None:
    class FakeResponse:
        text = " "

    class FakeModels:
        def generate_content(self, **request: str) -> FakeResponse:
            return FakeResponse()

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.models = FakeModels()

    monkeypatch.setattr("mintrag.generation.geminiGenerator.genai.Client", FakeClient)
    generator = GeminiGenerator(
        GeminiConfig(_env_file=None, GEMINI_API_KEY="test-key")
    )

    with pytest.raises(GenerationError, match="empty answer"):
        generator.generate("prompt")


def test_generator_reports_redacted_service_error(monkeypatch) -> None:
    class FakeModels:
        def generate_content(self, **request: str) -> None:
            raise RuntimeError("invalid key test-key; check the configured model")

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.models = FakeModels()

    monkeypatch.setattr("mintrag.generation.geminiGenerator.genai.Client", FakeClient)
    generator = GeminiGenerator(
        GeminiConfig(_env_file=None, GEMINI_API_KEY="test-key")
    )

    with pytest.raises(GenerationError) as error:
        generator.generate("prompt")

    assert "RuntimeError" in str(error.value)
    assert "check the configured model" in str(error.value)
    assert "test-key" not in str(error.value)
