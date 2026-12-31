from unittest.mock import Mock

from mintrag.commands.clear import Clear


class FakePipeline:
    def __init__(self) -> None:
        self.cleared = False

    def clear(self) -> None:
        self.cleared = True


def test_clear_command_clears_after_confirmation(monkeypatch, capsys) -> None:
    pipeline = FakePipeline()
    monkeypatch.setattr(
        "mintrag.commands.clear.confirm",
        lambda *args, **kwargs: Mock(ask=Mock(return_value=True)),
    )

    assert Clear(pipeline).execute()

    assert pipeline.cleared
    assert capsys.readouterr().out.strip() == "Database cleared."


def test_clear_command_keeps_database_when_confirmation_is_declined(monkeypatch) -> None:
    pipeline = FakePipeline()
    monkeypatch.setattr(
        "mintrag.commands.clear.confirm",
        lambda *args, **kwargs: Mock(ask=Mock(return_value=False)),
    )

    assert Clear(pipeline).execute()

    assert not pipeline.cleared
