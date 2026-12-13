"""Word fixes: matching, case, live reload, and the live-draft path."""

import json

from wldictate import wordfix
from wldictate.config import Config
from wldictate.textproc import TextFormatter
from wldictate.wordfix import WordFixer, format_rules, parse_rules

RULES = {"wild dictate": "wl-dictate", "harvester": "harvestr", "colour": "color"}


def test_whole_words_and_phrases_ignore_case():
    fix = WordFixer(RULES)
    assert fix.apply("I use wild   dictate daily") == "I use wl-dictate daily"
    assert fix.apply("the HARVESTER ran") == "the harvestr ran"
    # Inside a longer word, or joined by a hyphen/apostrophe: untouched.
    assert (
        fix.apply("colourful harvester-like harvestery")
        == "colourful harvester-like harvestery"
    )
    assert fix.apply("wild dictated") == "wild dictated"


def test_plural_and_possessive_endings_carry_over():
    fix = WordFixer(RULES)
    assert (
        fix.apply("two harvesters, the harvester's log")
        == "two harvestrs, the harvestr's log"
    )
    assert fix.apply("Harvesters ran") == "Harvestrs ran"
    assert fix.apply("colours") == "colors"


def test_punctuation_and_capital_first_letter():
    fix = WordFixer(RULES)
    assert fix.apply("Harvester, then wild dictate.") == "Harvestr, then wl-dictate."
    assert fix.apply("is it colour?") == "is it color?"


def test_longest_rule_wins_and_replacement_kept_as_written():
    fix = WordFixer({"new": "knew", "new york": "New York", "nasa": "NASA"})
    assert fix.apply("in new york now") == "in New York now"
    assert fix.apply("I new it, nasa said") == "I knew it, NASA said"


def test_empty_and_invalid_rules():
    assert not WordFixer({})
    assert not WordFixer({"  ": "x", "y": " "})
    assert WordFixer({}).apply("same text") == "same text"


def test_rule_text_round_trip():
    text = "wild dictate -> wl-dictate\nbad line\n -> nothing\nharvester->harvestr"
    rules = parse_rules(text)
    assert rules == {"wild dictate": "wl-dictate", "harvester": "harvestr"}
    assert parse_rules(format_rules(rules)) == rules


def test_formatter_applies_fixes_to_whole_live_draft():
    fix = WordFixer(RULES)
    f = TextFormatter(fixes=lambda: fix)
    f.on_utterance_start()
    # Correcting mode re-renders the whole draft: the phrase never shows wrong.
    assert f.peek(" wild") == "Wild"
    assert f.peek(" wild dictate is") == "Wl-dictate is"
    assert f.format_delta(" i like wild dictate.") == "I like wl-dictate."


def test_formatter_without_fixes_is_unchanged():
    f = TextFormatter()
    f.on_utterance_start()
    assert f.format_delta(" wild dictate") == "Wild dictate"


def test_config_round_trip_and_validation():
    cfg = Config.from_dict({"word_fixes": RULES})
    assert cfg.word_fixes == RULES and not cfg.warnings
    assert Config.from_dict(cfg.to_dict()).word_fixes == RULES
    bad = Config.from_dict({"word_fixes": {"a": 1}})
    assert bad.word_fixes == {} and bad.warnings


def test_live_rules_reload_when_config_changes(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"word_fixes": {"harvester": "harvestr"}}))
    live = wordfix._Live()
    assert live.get(path).apply("harvester") == "harvestr"
    path.write_text(json.dumps({"word_fixes": {"colour": "color"}}))
    import os

    os.utime(path, (1, 1))  # force a new mtime even on coarse filesystems
    assert live.get(path).apply("harvester colour") == "harvester color"
    path.write_text("{broken")
    os.utime(path, (2, 2))
    assert live.get(path).apply("colour") == "color"  # keeps the last good rules
