# Contextual dictation (experimental, hidden)

Contextual (LLM) dictation is unfinished and is not part of the release. It is
hidden unless the tray runs with `WL_DICTATE_EXPERIMENTAL=contextual` (or
`=1`) in its environment, for example:

```sh
systemctl --user set-environment WL_DICTATE_EXPERIMENTAL=contextual
systemctl --user restart wl-dictate.service
```

Without the flag, `contextual.enabled` reads as false everywhere: no
Contextual settings page, no contextual hotkey rows, no tray menu item, no
contextual hotkey, and the worker never calls an LLM. The config file keeps
your contextual settings untouched.

## How it works

Off by default. It needs an LLM endpoint. Turn it on in Settings, Contextual
page, or set `"contextual": {"enabled": true}`.

You talk as usual and the words are typed as usual. When you pause, an LLM
rewrites that utterance in place. It sees the focused window's name, your
selection, your clipboard, the last few exchanges and (with a vision model)
a screenshot of the focused window.

| you say | result |
|---|---|
| plain speech | grammar, punctuation and mishearings fixed, in a tone that fits the app. Your wording stays. |
| "reply to this saying I can't make it tonight" | the reply is typed, not the instruction |
| "give me the command to find what's using that port" | `lsof -i :8080` |
| "say good morning everyone in spanish" | `Buenos días a todos` |
| "actually make it more apologetic" (after a reply) | the previous output is rewritten |
| "literally ..." | the rest is typed exactly as said, without the LLM |

If the LLM is slow, down or misconfigured, your dictated text stays on screen
as it was. Speaking again before a rewrite arrives cancels it.

Make it sound like you:

```json
"contextual": {
  "persona": "I'm Taz. Casual with friends, lowercase ok. Sign work emails 'T'.",
  "vocabulary": ["Hyprland", "wl-dictate", "Qwen", "OpenRouter"],
  "app_hints": { "vesktop": "very casual, emoji fine", "betterbird": "professional email tone" }
}
```

- `persona`: who is speaking. Shapes tone and sign-offs.
- `vocabulary`: names and jargon. Sent to the LLM and to Whisper's decoder,
  and used by the personal lexicon.
- `app_hints`: window class to extra instruction.

### Endpoints

`contextual.profile` picks one. You can edit and add them on the Contextual
settings page.

| profile | API | endpoint | model |
|---|---|---|---|
| `local` (default) | OpenAI-compatible | `http://127.0.0.1:8890/v1` (llama.cpp) | `qwen3.5-9b` |
| `local35` | OpenAI-compatible | `http://127.0.0.1:8888/v1` | `qwen36-35b-a3b` |
| `openrouter` | OpenAI-compatible | `https://openrouter.ai/api/v1` | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` |
| `anthropic` | Anthropic | api.anthropic.com | `claude-haiku-4-5` |

`scripts/llama-contextual.sh` starts a local `llama-server`. Its settings are
in `~/.config/wl-dictate/llama.toml` (default: `scripts/llama.toml`):

```toml
[server]
model = "unsloth/Qwen3.5-9B-MTP-GGUF:Q4_K_M"  # any llama.cpp -hf spec
alias = "qwen3.5-9b"
port = 8890
ctx_size = 16384

[mtp]
enabled = true    # needs a GGUF that keeps the MTP layers
draft_max = 11    # raise if the log shows draft acceptance above 0.5, lower if below 0.2
draft_min = 0
```

Environment variables (`PORT`, `CTX_SIZE`, `MTP_DRAFT_MAX`, ...) override the file.

`wl-dictate --check-models` shows your VRAM and RAM and which local models
fit. With `contextual.auto_select` on (the default), a profile this machine
can't run is swapped for the largest local model that fits, then for a cloud
profile. Set it to `false` to always use `profile` as written.

API keys for cloud profiles go in a key file:

```sh
echo sk-or-... > ~/.config/wl-dictate/openrouter.key && chmod 600 ~/.config/wl-dictate/openrouter.key
echo sk-ant-... > ~/.config/wl-dictate/anthropic.key && chmod 600 ~/.config/wl-dictate/anthropic.key
```

or in the environment (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`). The file wins
if both are set.

Privacy: with `openrouter` or `anthropic`, your transcript, selection and
clipboard go to that provider. Screenshots go only to local endpoints unless
you set `screenshot: "always"`. The default profile is local.

