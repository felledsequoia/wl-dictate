"""wl-dictate Rust core (rust/), built as wldictate_native. One section per ported module."""

# wldictate/notify.py

def notify(message: str, *, title: str = "Dictation Tool", timeout_ms: int = 3000) -> None:
    """Show a desktop notification over D-Bus. Returns at once; best effort."""

def flush(timeout_ms: int = 1000) -> bool:
    """Wait up to timeout_ms for toasts still being sent. True when none is left."""

# wldictate/commands.py
def match_command(text: str) -> str | None:
    """Action id when text is exactly a voice command, else None."""

def strip_literal(text: str) -> str | None:
    """Text with the leading "literally" guard removed, or None."""
