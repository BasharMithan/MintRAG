from questionary import confirm

from lantern.commands.registry import Command
from lantern.pipeline import LanternPipeline


class Clear(Command):
    name = "clear"
    title = "Clear the database"

    def __init__(self, pipeline: LanternPipeline) -> None:
        self.pipeline = pipeline

    def execute(self) -> bool:
        should_clear = confirm(
            "Clear all indexed documents?", default=False
        ).ask()
        if should_clear:
            self.pipeline.clear()
            print("Database cleared.")
        return True
