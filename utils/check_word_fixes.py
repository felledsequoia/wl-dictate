"""Check that word fixes change no reference transcript (false corrections).

Applies a rule set to every ``NAME.txt`` reference in a LibriSpeech-style
directory and lists each sentence it would change. A good rule set changes
nothing here: these are ordinary English sentences, so any hit is a word
fix firing where it should not.

Usage:
    .venv/bin/python utils/check_word_fixes.py DATA_DIR            # rules from your config
    .venv/bin/python utils/check_word_fixes.py DATA_DIR rules.txt  # "heard -> wanted" lines

Prints a JSON summary line; exit status 1 when any sentence changed.
Never prints the rules themselves (they can be private).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wldictate.config import Config
from wldictate.wordfix import WordFixer, parse_rules


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    data = Path(argv[0])
    if len(argv) > 1:
        rules = parse_rules(Path(argv[1]).read_text(encoding="utf-8"))
    else:
        rules = Config.load().word_fixes
    fix = WordFixer(rules)
    refs = sorted(data.glob("*.txt"))
    changed = [p.stem for p in refs if fix.apply(t := p.read_text().strip()) != t]
    words = sum(len(p.read_text().split()) for p in refs)
    print(
        json.dumps(
            {
                "rules": len(fix.rules),
                "sentences": len(refs),
                "words": words,
                "changed": changed,
            }
        )
    )
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
