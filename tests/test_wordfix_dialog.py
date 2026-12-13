"""Recent-word tracking, rule merging, and the tray's save path."""

import json
import os

import pytest

from wldictate.settings_schema import changed_paths, needs_worker_restart
from wldictate.wordfix_recent import RecentWords, existing_rule, merge_rule


def test_recent_words_most_recent_first_and_distinct():
    r = RecentWords()
    r.add_text("I heard wild dictate today.")
    r.add_text("Wild again")
    assert r.last() == "again"
    assert r.words()[:3] == ["again", "Wild", "today"]
    assert [w.lower() for w in r.words()].count("wild") == 1


def test_recent_words_keeps_hyphen_and_apostrophe_and_caps_size():
    r = RecentWords(limit=3)
    r.add_text("don't wl-dictate a b c")
    assert r.words() == ["c", "b", "a"]
    r.add_text("wl-dictate")
    assert r.last() == "wl-dictate"


def test_recent_words_empty():
    assert RecentWords().last() == ""
    r = RecentWords()
    r.add_text("")
    r.add_text("...")
    assert r.words() == []


def test_merge_adds_and_overwrites_ignoring_case():
    rules = {"harvester": "harvestr"}
    out = merge_rule(rules, "  Wild   dictate ", " wl-dictate ")
    assert out == {"harvester": "harvestr", "Wild dictate": "wl-dictate"}
    again = merge_rule(out, "wild dictate", "WL-Dictate")
    assert again == {"harvester": "harvestr", "wild dictate": "WL-Dictate"}
    assert rules == {"harvester": "harvestr"}  # input untouched


@pytest.mark.parametrize(
    "heard,wanted", [("", "x"), ("x", ""), ("  ", "y"), ("y", "  ")]
)
def test_merge_rejects_empty(heard, wanted):
    with pytest.raises(ValueError):
        merge_rule({}, heard, wanted)


def test_existing_rule_lookup():
    assert (
        existing_rule({"Wild  Dictate": "wl-dictate"}, "wild dictate") == "wl-dictate"
    )
    assert existing_rule({}, "x") is None


def test_rule_change_is_live_not_restart():
    old = {"word_fixes": {"a": "b"}}
    new = {"word_fixes": {"a": "b", "wild dictate": "wl-dictate"}}
    assert changed_paths(old, new) == {"word_fixes"}
    assert not needs_worker_restart(old, new)


def test_saved_rule_reaches_next_utterance(tmp_path, monkeypatch):
    """Config save keeps other keys, and wordfix.current picks it up."""
    from wldictate import wordfix
    from wldictate.config import Config, config_path

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cfg = Config()
    cfg.engine = "whisper"
    cfg.save()
    assert wordfix.current().apply("wild dictate") == "wild dictate"
    cfg.word_fixes = merge_rule(cfg.word_fixes, "wild dictate", "wl-dictate")
    cfg.save()
    st = config_path().stat()
    os.utime(config_path(), (st.st_atime, st.st_mtime + 5))  # coarse mtime clocks
    assert wordfix.current().apply("say wild dictate") == "say wl-dictate"
    assert json.loads(config_path().read_text())["engine"] == "whisper"
    assert not config_path().with_suffix(".json.tmp").exists()


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_dialog_prefills_last_word_and_saves(qapp):
    from wldictate.wordfix_dialog import WordFixDialog

    saved = []
    d = WordFixDialog(["dictate", "wild"], {"harvester": "harvestr"}, saved.append)
    assert d.heard.currentText() == "dictate"
    d.wanted.setText("")
    d.save_button.click()
    assert saved == [] and d.note.text()  # empty field rejected
    d.heard.setCurrentText("wild")
    d.wanted.setText("wl")
    d.save_button.click()
    assert saved == [{"harvester": "harvestr", "wild": "wl"}]


def test_dialog_shows_existing_rule(qapp):
    from wldictate.wordfix_dialog import WordFixDialog

    d = WordFixDialog(["harvester"], {"harvester": "harvestr"}, lambda r: None)
    assert d.wanted.text() == "harvestr"
    assert "already" in d.note.text()
