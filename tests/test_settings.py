"""Settings schema + window: every setting maps to a real config value, the
window round-trips values, blocks invalid saves, and classifies changes."""

from __future__ import annotations

import os

import pytest

from wldictate.config import Config
from wldictate.settings_schema import (
    LIVE_PATHS,
    PAGES,
    all_settings,
    changed_paths,
    format_map,
    get_path,
    needs_worker_restart,
    parse_list,
    parse_map,
    set_path,
    with_defaults,
)


def test_every_setting_path_exists_in_config():
    data = Config().to_dict()
    paths = [s.path for s in all_settings()]
    assert len(paths) == len(set(paths)), "duplicate setting path"
    for path in paths:
        get_path(data, path)  # raises KeyError when the schema drifts


def test_choice_values_are_accepted_by_config():
    for s in all_settings():
        if s.kind != "choice":
            continue
        for value, _label in s.choices:
            data = Config().to_dict()
            set_path(data, s.path, value)
            cfg = Config.from_dict(data)
            assert get_path(cfg.to_dict(), s.path) == value, (
                s.path,
                value,
                cfg.warnings,
            )


def test_wake_phrase_is_a_text_setting():
    by_path = {s.path: s for s in all_settings()}
    assert by_path["hands_free.wake_phrase"].kind == "str"
    assert by_path["hands_free.stop_phrase"].kind == "str"


def test_restart_classification():
    old = Config().to_dict()
    new = Config().to_dict()
    set_path(new, "ui.sound_cues", not old["ui"]["sound_cues"])
    assert changed_paths(old, new) == {"ui.sound_cues"}
    assert not needs_worker_restart(old, new)
    set_path(new, "hands_free.wake_phrase", "okay computer")
    assert needs_worker_restart(old, new)
    assert "hands_free.wake_word" in LIVE_PATHS


def test_reset_page_restores_defaults_only_on_that_page():
    defaults = Config().to_dict()
    current = Config().to_dict()
    set_path(current, "hands_free.wake_phrase", "okay computer")
    set_path(current, "ui.osd", False)
    page = next(p for p in PAGES if p.key == "handsfree")
    out = with_defaults(page, current, defaults)
    assert out["hands_free"]["wake_phrase"] == "hey dictate"
    assert out["ui"]["osd"] is False


def test_list_and_map_text_round_trip():
    assert parse_list(" a \n\n b\n") == ["a", "b"]
    data = {"vesktop": "casual: emoji fine", "kitty": "terse"}
    assert parse_map(format_map(data)) == {
        "vesktop": "casual: emoji fine",
        "kitty": "terse",
    }
    assert parse_map("no colon\n: empty key\nk:\n") == {}


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    return QApplication.instance() or QApplication(["test"])


def _editors(window):
    return {e.setting.path: e for e in window._editors}


def test_window_round_trips_every_value(qapp):
    from wldictate.settings_ui import SettingsWindow

    data = Config().to_dict()
    window = SettingsWindow(data)
    assert window._current() == data
    assert not window._save_button.isEnabled()


def test_window_saves_new_wake_phrase(qapp):
    from wldictate.settings_ui import SettingsWindow

    window = SettingsWindow(Config().to_dict())
    saved = []
    window.saved.connect(lambda before, after: saved.append((before, after)))
    _editors(window)["hands_free.wake_phrase"].widget.setText("okay computer")
    assert window._save_button.isEnabled()
    window._save()
    assert len(saved) == 1
    before, after = saved[0]
    assert before["hands_free"]["wake_phrase"] == "hey dictate"
    assert after["hands_free"]["wake_phrase"] == "okay computer"
    assert not window._save_button.isEnabled()  # clean after save


def test_window_blocks_invalid_save(qapp):
    from wldictate.settings_ui import SettingsWindow

    window = SettingsWindow(Config().to_dict())
    saved = []
    window.saved.connect(lambda *a: saved.append(a))
    _editors(window)["hands_free.wake_phrase"].widget.setText("!!!")
    window._save()
    assert saved == []
    assert "Not saved" in window._status.text()


def test_profile_card_edits_endpoint(qapp):
    from wldictate.settings_ui import SettingsWindow

    window = SettingsWindow(Config().to_dict())
    card = window._profiles
    name = card._picker.currentText()
    card._fields["model"].setText("my-model")
    assert window._current()["contextual"]["profiles"][name]["model"] == "my-model"


def test_key_file_is_owner_only(tmp_path):
    from wldictate.settings_extras import write_key_file

    path = write_key_file(str(tmp_path / "sub" / "k.key"), " sk-test \n")
    assert open(path).read() == "sk-test\n"
    assert os.stat(path).st_mode & 0o777 == 0o600
