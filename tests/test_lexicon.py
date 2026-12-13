"""Personal lexicon: phonetic keys, sound-alike matching, safety, flag wiring."""

from __future__ import annotations

import json

import pytest

from wldictate import lexicon_live
from wldictate.config import Config
from wldictate.lexicon import LexiconMatcher, load_common
from wldictate.phonetic import edit_distance, phonetic_key, similarity
from wldictate.textproc import TextFormatter
from wldictate.wordfix import WordFixer

ENTRIES = ["harvestr", "wl-dictate", "vLLM", "Hyprland", "Parakeet", "Kubernetes"]


@pytest.fixture(scope="module")
def matcher() -> LexiconMatcher:
    return LexiconMatcher(ENTRIES)


def test_phonetic_key_groups_sound_alikes():
    assert phonetic_key("harvester") == phonetic_key("harvestr")
    assert phonetic_key("wild dictate") == phonetic_key("wl-dictate")
    assert phonetic_key("Hyperland") == phonetic_key("hyprland")
    assert phonetic_key("knight") == phonetic_key("night")
    assert phonetic_key("phone") == phonetic_key("fone")
    assert phonetic_key("harvestr") != phonetic_key("parakeet")


def test_edit_distance_and_similarity():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("abc", "abcdef", limit=1) == 2  # early exit: limit + 1
    assert similarity("same", "same") == 1.0
    assert similarity("", "") == 1.0


@pytest.mark.parametrize(
    ("heard", "fixed"),
    [
        ("I ran the harvester today.", "I ran the harvestr today."),
        ("Use wild dictate for this", "Use wl-dictate for this"),
        ("Hyperland is nice", "Hyprland is nice"),
        ("we deploy paraket and kuber nettys", "we deploy Parakeet and Kubernetes"),
        ("Harvester is up", "harvestr is up"),
    ],
)
def test_sound_alikes_are_corrected(matcher, heard, fixed):
    assert matcher.apply(heard) == fixed


@pytest.mark.parametrize(
    "text",
    [
        "The harvest was good and the wild dogs were quiet.",
        "Please dictate a letter to the new keeper.",
        "He took a parachute and a packet of crackers.",
        "Keep the cuber net and the hyper links.",
        "a v l l m server",
    ],
)
def test_common_english_is_untouched(matcher, text):
    assert matcher.apply(text) == text


def test_common_words_are_protected_even_if_in_lexicon():
    m = LexiconMatcher(["Parakeets"])  # "parakeet" is not protected, "market" is
    assert m.apply("the market is open") == "the market is open"
    assert load_common() and "the" in load_common()


def test_ambiguous_match_is_left_alone():
    m = LexiconMatcher(["harvestor", "harvestar"])
    assert m.apply("the harvester") == "the harvester"


def test_deterministic_and_idempotent(matcher):
    text = "ask wild dictate about the harvester and Hyperland"
    first = matcher.apply(text)
    assert all(matcher.apply(text) == first for _ in range(20))
    assert matcher.apply(first) == first
    assert LexiconMatcher(reversed(ENTRIES)).apply(text) == first


def test_words_must_be_adjacent_without_punctuation(matcher):
    assert matcher.apply("wild, dictate") == "wild, dictate"
    assert matcher.apply("wild.\ndictate") == "wild.\ndictate"


def test_empty_lexicon_is_a_noop():
    m = LexiconMatcher([])
    assert not m and m.apply("harvester") == "harvester"


def _write(path, **raw):
    path.write_text(json.dumps(raw))
    return path


def test_flag_off_is_plain_word_fixes(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    cfg = Config.from_dict({"word_fixes": {"harvester": "harvestr"}})
    built = lexicon_live.build(cfg)
    assert isinstance(built, WordFixer) and not cfg.lexicon.enabled
    assert built.apply("the harvester") == "the harvestr"


def test_flag_on_adds_lexicon_after_word_fixes():
    raw = {
        "word_fixes": {"foo": "bar"},
        "lexicon": {"enabled": True, "use_mined": False},
    }
    cfg = Config.from_dict({**raw, "contextual": {"vocabulary": ["Hyprland"]}})
    built = lexicon_live.build(cfg, mined=[])
    assert built.apply("foo and Hyperland") == "bar and Hyprland"


def test_mined_words_join_the_lexicon(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    mined = tmp_path / "wl-dictate" / "lexicon.txt"
    mined.parent.mkdir()
    mined.write_text("Hyprland\nharvestr\n")
    on = Config.from_dict({"lexicon": {"enabled": True}})
    assert lexicon_live.build(on).apply("Hyperland") == "Hyprland"
    off = Config.from_dict({"lexicon": {"enabled": True, "use_mined": False}})
    assert not hasattr(lexicon_live.build(off), "matcher")


def test_live_provider_rebuilds_when_config_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    path = tmp_path / "config.json"
    live = lexicon_live._Live()
    _write(path, contextual={"vocabulary": ["Hyprland"]})
    assert live.get(path).apply("Hyperland") == "Hyperland"
    _write(path, contextual={"vocabulary": ["Hyprland"]}, lexicon={"enabled": True})
    import os

    os.utime(path, (1, path.stat().st_mtime + 5))
    assert live.get(path).apply("Hyperland") == "Hyprland"


def test_formatter_uses_the_corrector_and_is_stable(matcher):
    fmt = TextFormatter(fixes=lambda: matcher)
    fmt.on_utterance_start()
    assert "wl-dictate" in fmt.format_delta(" ask wild dictate")


def test_config_roundtrip():
    cfg = Config.from_dict({"lexicon": {"enabled": True, "use_mined": False}})
    assert cfg.lexicon.enabled and not cfg.lexicon.use_mined and not cfg.warnings
    assert Config.from_dict(cfg.to_dict()).lexicon == cfg.lexicon
    assert Config().lexicon.enabled is False


def test_spans_of_ordinary_words_are_left_alone():
    m = LexiconMatcher(["Nothingnew", "Ratelimit"])
    assert m.apply("we found nothing new and hit the rate limit") == (
        "we found nothing new and hit the rate limit"
    )


def test_plural_of_lexicon_word_is_kept_and_misheard_plural_keeps_s():
    m = LexiconMatcher(["harvestr", "kubernetes"], common=frozenset())
    assert m.apply("two harvestrs ran") == "two harvestrs ran"
    assert m.apply("two harvesters ran") == "two harvestrs ran"
    assert m.apply("one harvester ran") == "one harvestr ran"
    assert m.apply("kubernetes") == "kubernetes"
