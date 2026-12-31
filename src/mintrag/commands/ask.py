from questionary import text

from mintrag.commands.registry import Command
from mintrag.pipeline import MintRAGPipeline


class Ask(Command):
    name = "ask"
    title = "Ask a question"

    def __init__(self, pipeline: MintRAGPipeline) -> None:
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
