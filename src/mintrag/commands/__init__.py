from mintrag.commands.ask import Ask as Ask
from mintrag.commands.clear import Clear as Clear
from mintrag.commands.ingest import Ingest as Ingest
from mintrag.commands.quit import Quit as Quit
from mintrag.commands.registry import Command as Command
from mintrag.commands.registry import CommandRegistry as CommandRegistry
from mintrag.pipeline import MintRAGPipeline


def initializeCommands() -> CommandRegistry:
    pipeline = MintRAGPipeline()
    commands = CommandRegistry()
    commands.register(Ingest(pipeline))
    commands.register(Ask(pipeline))
    commands.register(Clear(pipeline))
    commands.register(Quit())
    return commands