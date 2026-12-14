"""Mine a personal word list (names, jargon, project names) from your own text.

Sources (each optional; missing ones are skipped):
  * Hermes session store: user-role messages in ~/.hermes/state.db
  * Obsidian vaults: *.md in folders holding a ``.obsidian`` directory
  * git commit subjects of repos directly under /mnt/nasirjones/py/*

Words that are ordinary English (``rust/wl-dictate/assets/common_words.txt``), emails,
URLs, paths, hex, token-like strings and one-off typos (must occur 3+ times in
2+ documents) are dropped. The result goes to ``$XDG_DATA_HOME/wl-dictate/
lexicon.txt`` (default ``~/.local/share/wl-dictate``), never into the repo.

PRIVACY: prints counts only, never the words.

    python3 utils/mine_lexicon.py [--out PATH] [--no-hermes] ...
"""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMMON_WORDS_FILE = ROOT / "rust" / "wl-dictate" / "assets" / "common_words.txt"


def load_common(limit: int) -> frozenset[str]:
    """The ``limit`` most frequent English words (empty set if missing)."""
    try:
        lines = COMMON_WORDS_FILE.read_text(encoding="utf-8").split("\n", limit)[:limit]
    except OSError:
        return frozenset()
    return frozenset(w for w in lines if w)


def lexicon_path() -> Path:
    """Where wl-dictate reads the mined list (``lexicon_live::lexicon_path``)."""
    data = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(data) / "wl-dictate" / "lexicon.txt"

HERMES_DB = Path("~/.hermes/state.db").expanduser()
VAULT_MARKER = ".obsidian"
VAULT_SEARCH = [Path("/mnt/nasirjones/cloud"), Path("/mnt/nasirjones/docker/obsidian")]
VAULT_SEARCH += [Path("/mnt/nasirjones/Projects")]
REPOS_DIR = Path("/mnt/nasirjones/py")
MIN_COUNT, MIN_DOCS, MAX_WORDS = 3, 2, 3000
MIN_LEN, MAX_LEN = 4, 20
MAX_FILE_BYTES = 2_000_000
MAX_MESSAGES, MAX_MESSAGE_CHARS = (
    6000,
    20_000,
)  # newest user messages; keeps mining fast

_STRIP = re.compile(
    r"```.*?```|`[^`\n]*`|https?://\S+|www\.\S+|\S+@\S+\.\S+|(?:~|\.{0,2})/[\w./~-]{2,}|\S+_\S+",
    re.S,
)
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z][A-Za-z0-9]*)*")
_HEX = re.compile(r"[0-9a-fA-F]{6,}")


def hermes_texts(db: Path) -> Iterator[str]:
    if not db.exists():
        return
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    try:
        query = (
            "SELECT substr(content, 1, ?) FROM messages WHERE role = 'user' "
            "ORDER BY id DESC LIMIT ?"
        )
        for (text,) in con.execute(query, (MAX_MESSAGE_CHARS, MAX_MESSAGES)):
            if isinstance(text, str):
                yield text
    finally:
        con.close()


def find_vaults(roots: Iterable[Path]) -> list[Path]:
    found: set[Path] = set()
    for root in roots:
        if root.exists():
            found.update(marker.parent for marker in root.glob(f"**/{VAULT_MARKER}"))
    return sorted(found)


def vault_texts(vaults: Iterable[Path]) -> Iterator[str]:
    for vault in vaults:
        for note in vault.rglob("*.md"):
            try:
                if note.stat().st_size <= MAX_FILE_BYTES:
                    yield note.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue


def git_texts(base: Path) -> Iterator[str]:
    for git in sorted(base.glob("*/.git")):
        cmd = ["git", "-C", str(git.parent), "log", "--format=%s", "-n", "2000"]
        try:
            out = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30, check=False
            )
        except (OSError, subprocess.SubprocessError):
            continue
        yield from out.stdout.splitlines()


def _secretish(tok: str) -> bool:
    digits = sum(c.isdigit() for c in tok)
    mixed = any(c.islower() for c in tok) and any(c.isupper() for c in tok[1:])
    return (
        digits > 2
        or bool(digits and mixed)
        or tok.lower().startswith(("sk-", "ghp", "xox"))
    )


def tokens(text: str) -> Iterator[str]:
    for tok in _TOKEN.findall(_STRIP.sub(" ", text)):
        if (
            MIN_LEN <= len(tok) <= MAX_LEN
            and not _HEX.fullmatch(tok)
            and not _secretish(tok)
        ):
            yield tok


def mine(texts: Iterable[str], common: frozenset[str]) -> list[str]:
    counts: Counter[str] = Counter()
    docs: Counter[str] = Counter()
    forms: dict[str, Counter[str]] = {}
    for text in texts:
        seen: set[str] = set()
        for tok in tokens(text):
            low = tok.lower()
            if low in common:
                continue
            counts[low] += 1
            forms.setdefault(low, Counter())[tok] += 1
            seen.add(low)
        docs.update(seen)
    keep = [w for w, n in counts.items() if n >= MIN_COUNT and docs[w] >= MIN_DOCS]
    keep.sort(key=lambda w: (-counts[w], w))
    return [forms[w].most_common(1)[0][0] for w in keep[:MAX_WORDS]]


def counted(name: str, texts: Iterable[str], tally: dict[str, int]) -> Iterator[str]:
    tally[name] = 0
    for text in texts:
        tally[name] += 1
        yield text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=lexicon_path())
    ap.add_argument("--no-hermes", action="store_true")
    ap.add_argument("--no-vaults", action="store_true")
    ap.add_argument("--no-git", action="store_true")
    args = ap.parse_args()
    tally: dict[str, int] = {}
    streams: list[Iterator[str]] = []
    if not args.no_hermes:
        streams.append(counted("hermes", hermes_texts(HERMES_DB), tally))
    if not args.no_vaults:
        vaults = find_vaults(VAULT_SEARCH)
        print(f"vaults found: {len(vaults)}")
        streams.append(counted("obsidian", vault_texts(vaults), tally))
    if not args.no_git:
        streams.append(counted("git", git_texts(REPOS_DIR), tally))
    words = mine((t for s in streams for t in s), load_common(50_000))
    print("documents:", tally)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(words) + "\n", encoding="utf-8")
    args.out.chmod(0o600)
    print(f"mined lexicon: {len(words)} words -> {args.out}")


if __name__ == "__main__":
    main()
