"""Regenerate rust/wl-dictate/assets/common_words.txt (public English frequency data).

Needs the ``wordfreq`` package, which the app does not depend on:
    uvx --from wordfreq python utils/make_common_words.py
The list is ordered most-frequent first; the lexicon corrector treats the top
of it as "ordinary English, never touch" and the miner skips all of it.
"""

from __future__ import annotations

import re
from pathlib import Path

COUNT = 50_000
OUT = (
    Path(__file__).resolve().parent.parent
    / "rust" / "wl-dictate" / "assets" / "common_words.txt"
)


def main() -> None:
    from wordfreq import top_n_list

    words = [
        w for w in top_n_list("en", COUNT + 2000) if re.fullmatch(r"[a-z][a-z']*", w)
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(words[:COUNT]) + "\n", encoding="utf-8")
    print(f"wrote {min(len(words), COUNT)} words to {OUT}")


if __name__ == "__main__":
    main()
