"""Exceptions shared by the layers. Kept apart so the tool definitions can use them without importing the MAVLink or
HTTP modules."""


class LinkError(Exception):
    """The autopilot link failed, or the autopilot rejected a command."""


class CameraError(Exception):
    """The camera API is unreachable or answered with an error."""


class ExecError(Exception):
    """A step did not finish: timed out, or the vehicle or camera is not available."""
