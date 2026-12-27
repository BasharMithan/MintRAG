from questionary import text

from lantern.commands.registry import Command
from lantern.pipeline import LanternPipeline


class Ask(Command):
    name = "ask"
    title = "Ask a question"

    def __init__(self, pipeline: LanternPipeline) -> None:
        self.pipeline = pipeline

    def execute(self) -> bool:
        question = text("What would you like to know?").ask()
        if question is None:
            return True

        answer = self.pipeline.ask(question)
        print(f"\n{answer.text}\n")
        print("Sources:")
        for index, chunk in enumerate(answer.sources, start=1):
            print(f"  [{index}] {chunk.source} (chunk {chunk.index})")
        return True
