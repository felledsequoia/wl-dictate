"""Synthesize the jargon eval clips for the word-boosting study (espeak-ng).

TTS is a PROXY for a real voice: espeak is robotic and its errors differ
from a human's, so absolute numbers do not transfer; the comparison between
methods on the same audio is what this gives.

Writes ``OUT/manifest.json`` and ``OUT/<voice>/<n>.wav`` (16 kHz mono).
Sentences with an even index are "train" (post-fix rules are learned from
voice 0 of these); odd ones are held-out sentences. Voices 1-2 give
different mistakes for the same terms (spelling variants).

    .venv/bin/python utils/word_boost_clips.py /mnt/SSD2/wl-boost-clips
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ESPEAK = "/usr/bin/espeak-ng"
# (name, espeak voice, words per minute, pitch)
VOICES = (
    ("v0", "en-us", 160, 50),
    ("v1", "en-gb-x-rp", 150, 40),
    ("v2", "en-us+f3", 175, 60),
)
# Canonical term -> how it is said aloud.
SPOKEN = {
    "harvestr": "harvester",
    "wl-dictate": "W L dictate",
    "Hyprland": "Hyperland",
    "vLLM": "V L L M",
    "Obsidian": "Obsidian",
    "Parakeet": "Parakeet",
    "ggml": "G G M L",
    "PipeWire": "pipe wire",
    "Quickshell": "quick shell",
    "ydotool": "Y dotool",
    "Waybar": "way bar",
    "Syncthing": "sync thing",
    "onnx-asr": "onyx A S R",
    "Ollama": "Oh lama",
    "Zellij": "Zellij",
}
SENTENCES = [
    "I restarted harvestr after the config change.",
    "The wl-dictate service crashed again this morning.",
    "Hyprland keeps the focus on the wrong window.",
    "We serve the model with vLLM on the second card.",
    "My notes live in Obsidian and sync to the server.",
    "Parakeet is faster than Whisper on this machine.",
    "The ggml backend failed to allocate memory.",
    "PipeWire dropped the microphone after the update.",
    "Quickshell draws the status bar and the tray.",
    "Type the text with ydotool instead of the virtual keyboard.",
    "Waybar shows the battery and the clock.",
    "Syncthing copied the vault to the laptop overnight.",
    "The onnx-asr package loads the model from the cache.",
    "Ollama and vLLM both want the same graphics card.",
    "Zellij has three panes open for the build.",
    "Open a terminal in Hyprland and start harvestr.",
    "Is wl-dictate still using Parakeet for the live preview?",
    "Obsidian crashed when Syncthing touched the vault.",
    "The ggml file is smaller than the ONNX export.",
    "PipeWire routes the audio to wl-dictate without echo.",
    "Please check whether vLLM is still running.",
    "Waybar and Quickshell cannot both own the top edge.",
    "I tested Ollama, then switched to vLLM for batching.",
    "The harvestr logs say the worker restarted twice.",
    "ydotool needs a running daemon to type anything.",
    "Parakeet and onnx-asr share one model download.",
    "Hyprland reloads the config whenever the file changes.",
    "Zellij keeps the session alive after I close the window.",
    "Does Syncthing sync the Obsidian plugins folder too?",
    "The ggml version of Parakeet runs on the AMD card.",
    "wl-dictate sends the text to the focused window.",
    "I wrote the notes in Obsidian and committed harvestr.",
    "PipeWire and Hyprland both restarted after the upgrade.",
    "Run vLLM on the first card and Ollama on the other.",
    "Quickshell crashed so Waybar came back automatically.",
    "The tray icon for wl-dictate is drawn by Quickshell.",
    "We replaced Whisper with Parakeet last week.",
    "Is harvestr using the ggml build or the ONNX one?",
    "ydotool and Waybar are both in the package list.",
    "Syncthing is paused while harvestr is writing logs.",
    "The onnx-asr decoder is a short Python loop.",
    "Ollama downloaded the weights before vLLM started.",
]


def synthesize(text: str, voice: tuple[str, str, int, int], out: Path) -> None:
    name, v, wpm, pitch = voice
    cmd = [ESPEAK, "-v", v, "-s", str(wpm), "-p", str(pitch), "-w", str(out), text]
    subprocess.run(cmd, check=True, capture_output=True, timeout=30)
    # espeak writes 22.05 kHz: resample to 16 kHz mono 16-bit.
    tmp = out.with_suffix(".tmp.wav")
    ff = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(out),
        "-ar",
        "16000",
        "-ac",
        "1",
        str(tmp),
    ]
    subprocess.run(ff, check=True, timeout=30)
    tmp.replace(out)


def spoken_form(text: str) -> str:
    for term, said in SPOKEN.items():
        text = text.replace(term, said)
    return text


def main(out_dir: Path) -> None:
    clips = []
    for vi, voice in enumerate(VOICES):
        (out_dir / voice[0]).mkdir(parents=True, exist_ok=True)
        for i, text in enumerate(SENTENCES):
            wav = out_dir / voice[0] / f"{i:02d}.wav"
            synthesize(spoken_form(text), voice, wav)
            terms = [t for t in SPOKEN if t in text]
            split = "train" if i % 2 == 0 else "heldout"
            clips.append(
                {
                    "wav": str(wav),
                    "ref": text,
                    "terms": terms,
                    "voice": vi,
                    "split": split,
                }
            )
    (out_dir / "manifest.json").write_text(json.dumps(clips, indent=1))
    print(f"{len(clips)} clips in {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
