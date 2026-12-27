from questionary import Choice, select

from lantern.commands import initializeCommands
from lantern.exceptions import LanternError
from lantern.ports import LanternInterface


class CLI(LanternInterface):
    def __init__(self) -> None:
        self.version = "v0.1"
        self.commandRegistry = initializeCommands()


    def run(self) -> None:
        while True:
            try:
                action = select(
                    "Choose an action:",
                    choices=[
                        Choice(title=command.title, value=command.name)
                        for command in self.commandRegistry.all()
                    ],
                ).ask()
            except (KeyboardInterrupt, EOFError):
                return

            if action is None:
                return

            try:
                if not self.commandRegistry.get(action).execute():
                    return
            except LanternError as error:
                print(f"Lantern error: {error}")
            except (KeyboardInterrupt, EOFError):
                return


if __name__ == "__main__":
    CLI().run()
