# Word fixes: adding rules and noticing hand corrections

## What exists

- Settings > Typing > Word fixes: edit all rules as `heard -> wanted` lines.
- Tray > **Add word fix…**: small dialog, "Heard" is filled with the last
  dictated word, the dropdown holds the last 20 distinct words.
- The tray learns recent words from the worker's existing `commit` event
  (the text that was just typed). Words stay in memory, nothing new is logged.
- Saving goes through the normal settings save (atomic write, other keys kept).
  The worker re-reads the config file when it changes, so no restart happens.
  If you add a fix for a word that already has one, the dialog shows the
  old replacement and Save overwrites it.

![dialog](word-fix-dialog.png)

## Can the app notice that you edited dictated text by hand?

Tested on this machine (Hyprland, Wayland) with the accessibility bus (AT-SPI)
and a listener for text changes.

| Source | Result |
| --- | --- |
| GTK3 text field | Works. Insert and delete events arrive with the text. |
| Qt apps | The bus lists Qt apps (quickshell, CoolerControl). Not probed for text. The PyQt5 wheel used by wl-dictate has no accessibility plugin, so it could not be tested with a Qt test app. |
| Firefox, Discord, other Electron/Chromium | Never appeared on the bus, even after a listener was registered. They normally need accessibility switched on at startup. Not reliable. |
| Terminals (kitty) | Expose no text. Nothing to see. |
| Clipboard | Only changes when you copy. Says nothing about edits. |
| Wayland itself | No protocol lets one app read another app's text or keystrokes. |

Other problems even where events arrive:

- An AT-SPI listener sees text from every app that exposes it, including
  passwords typed in some fields. That is a big privacy step for a dictation tool.
- It needs `python-gobject` and AT-SPI from the system Python (not in the app's
  venv), so a helper process would be needed.
- Matching an edit back to a dictated word means guessing (typos, rewrites and
  unrelated typing all look alike).

## Verdict and recommendation

Not reliable and not small, so it is **not implemented**. Keep the explicit
flow: dictate, notice the mistake, open **Add word fix…** from the tray (the last
word is already filled in). If wanted later, a follow-up could be an opt-in
helper limited to GTK/Qt fields that proposes a rule through a notification, and
never stores text.
