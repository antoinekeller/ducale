"""Exceptions shared by the layers. Kept apart so the tool definitions can use them without importing the MAVLink or
HTTP modules."""


class LinkError(Exception):
    """The autopilot link failed, or the autopilot rejected a command."""


class CameraError(Exception):
    """The camera API is unreachable or answered with an error."""


class StopRequested(KeyboardInterrupt):
    """Hold was requested from another thread (the terminal UI's Esc). Raised inside the step that is waiting, so the agent
    holds the vehicle exactly as it does for Ctrl-C; being a KeyboardInterrupt it is handled by the same code."""


class PilotTookOver(Exception):
    """The flight mode left the autonomous modes while a step was waiting: the pilot took control with the RC. Nothing more is sent to the
    autopilot (no hold either, that would fight the pilot) and the rest of the plan is dropped."""

    def __init__(self, mode):
        super().__init__(mode)
        self.mode = mode


class ExecError(Exception):
    """A step did not finish: timed out, or the vehicle or camera is not available."""
