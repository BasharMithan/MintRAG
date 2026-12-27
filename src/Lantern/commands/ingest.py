from pathlib import Path

from questionary import path

from lantern.commands.registry import Command
from lantern.pipeline import LanternPipeline


class Ingest(Command):
    name = "ingest"
    title = "Ingest a document"

    def __init__(self, pipeline: LanternPipeline) -> None:
        self.pipeline = pipeline

    def execute(self) -> bool:
        source = path("Enter the document path:", default=".").ask()
        if source is None:
            return True

        document = self.pipeline.ingest(Path(source))
        print(
            f"Indexed {document.source} into {len(document.chunks or [])} chunks."
        )
        return True
