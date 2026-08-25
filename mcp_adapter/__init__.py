"""MCP adapter for the Document Search Platform.

Deliberately **not** named ``mcp``: a local package with that name shadows the
installed MCP SDK. The previous layout worked around the collision by appending
itself to the SDK's ``__path__``, which meant ``python -m mcp.server`` resolved to
the SDK's own module and the documented OpenClaw command started the wrong program.
"""

__all__ = ["tools", "server"]
