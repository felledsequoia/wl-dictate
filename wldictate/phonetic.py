"""Sound-alike keys and edit distance.

:func:`phonetic_key` is a Metaphone-style key: the consonant skeleton of how
a word is *said*, so "harvester" and "harvestr" (or "wild dictate" and
"wl-dictate" once spaces and hyphens are removed) land within one edit of
each other. Differences from textbook Metaphone, on purpose:

* ``W`` is always kept and ``Y`` before a vowel: lexicon entries are often
  abbreviations ("wl", "vllm") whose letters are all pronounced.
* Only the key is compared, never shown; it need not be a real Metaphone.

Chosen over Double Metaphone: one key per word keeps the index and the
tests small, and the spelling-similarity check does the disambiguation.

Implemented in Rust (``rust/wldictate-core/src/phonetic.rs``).
"""

from wldictate_native import edit_distance, phonetic_key, similarity

__all__ = ["edit_distance", "phonetic_key", "similarity"]
