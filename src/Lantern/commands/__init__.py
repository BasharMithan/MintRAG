from lantern.commands.ask import Ask as Ask
from lantern.commands.clear import Clear as Clear
from lantern.commands.ingest import Ingest as Ingest
from lantern.commands.quit import Quit as Quit
from lantern.commands.registry import Command as Command
from lantern.commands.registry import CommandRegistry as CommandRegistry
from lantern.pipeline import LanternPipeline


def initializeCommands() -> CommandRegistry:
    pipeline = LanternPipeline()
    commands = CommandRegistry()
    commands.register(Ingest(pipeline))
    commands.register(Ask(pipeline))
    commands.register(Clear(pipeline))
    commands.register(Quit())
    return commands