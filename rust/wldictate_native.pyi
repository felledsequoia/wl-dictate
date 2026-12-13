"""System I/O for wl-dictate, written in Rust (src/lib.rs)."""

def notify(message: str, *, title: str = "Dictation Tool", timeout_ms: int = 3000) -> None:
    """Show a desktop notification over D-Bus. Returns at once; best effort."""

def flush(timeout_ms: int = 1000) -> bool:
    """Wait up to timeout_ms for toasts still being sent. True when none is left."""
