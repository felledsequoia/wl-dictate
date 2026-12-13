"""Contextual transform: output cleaning, context capture, key resolution,
prompt assembly — no network, no audio."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from wldictate.config import ContextualConfig, ContextualProfile
from wldictate.transform import (
    ScreenContext,
    Transformer,
    TransformError,
    TransformUnavailable,
    _clean_output,
    build_user_message,
    capture_context,
    make_backend,
    resolve_api_key,
)
import wldictate.transform as transform_mod


# ── _clean_output ────────────────────────────────────────────────────────────


def test_clean_strips_think_blocks():
    assert _clean_output("<think>hmm\nokay</think>Hello there.") == "Hello there."
    assert _clean_output("a<think>x</think>b<think>y</think>c") == "abc"


def test_clean_strips_orphan_leading_think_close():
    # Reasoning models sometimes emit only the closing tag mid-stream.
    assert _clean_output("some reasoning...</think>\nFinal text.") == "Final text."


def test_clean_strips_code_fence():
    assert _clean_output("```\nhello world\n```") == "hello world"
    assert _clean_output("```text\nhello\n```") == "hello"


def test_clean_strips_wrapping_quotes():
    assert _clean_output('"Hello there."') == "Hello there."
    assert _clean_output("“Hello.”") == "Hello."
    # Interior quotes are untouched.
    assert _clean_output('He said "hi" to me') == 'He said "hi" to me'


def test_clean_plain_text_passthrough():
    assert _clean_output("  Fix the bug.  ") == "Fix the bug."


# ── capture_context ──────────────────────────────────────────────────────────


class _Capture:
    """subprocess.run stand-in: per-argv canned results."""

    def __init__(self, results):
        self.results = results  # first argv token -> (returncode, stdout)
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        rc, out = self.results.get(cmd[0], (1, ""))
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(returncode=rc, stdout=out, stderr="")


def test_capture_context_collects_all_sources(monkeypatch):
    cap = _Capture(
        {
            "hyprctl": (0, '{"class": "kitty", "title": "~/src — zsh"}'),
            "wl-paste": (0, "selected words"),
        }
    )
    monkeypatch.setattr(subprocess, "run", cap)
    ctx = capture_context(max_chars=100, env={})
    assert ctx.window_class == "kitty"
    assert ctx.window_title == "~/src — zsh"
    assert ctx.selection == "selected words"
    assert ctx.clipboard == "selected words"
    # Selection uses --primary; clipboard doesn't.
    pastes = [c for c, _ in cap.calls if c[0] == "wl-paste"]
    assert any("--primary" in c for c in pastes)
    assert any("--primary" not in c for c in pastes)


def test_capture_context_degrades_on_failure(monkeypatch):
    cap = _Capture(
        {
            "hyprctl": (1, ""),
            "wl-paste": (0, TimeoutError("slow")),
        }
    )
    monkeypatch.setattr(subprocess, "run", cap)
    ctx = capture_context(max_chars=100, env={})
    assert ctx == ScreenContext()  # everything empty, nothing raised


def test_capture_context_truncates_and_drops_binary(monkeypatch):
    cap = _Capture(
        {
            "hyprctl": (0, "{}"),
            "wl-paste": (0, "x" * 50),
        }
    )
    monkeypatch.setattr(subprocess, "run", cap)
    ctx = capture_context(max_chars=10, env={})
    assert ctx.selection.startswith("x" * 10)
    assert ctx.selection.endswith("…[truncated]")

    cap = _Capture({"hyprctl": (0, "{}"), "wl-paste": (0, "PNG\x00binary")})
    monkeypatch.setattr(subprocess, "run", cap)
    assert capture_context(max_chars=10, env={}).clipboard == ""


# ── key resolution / backend selection ───────────────────────────────────────


def test_key_file_wins_over_env(tmp_path, monkeypatch):
    key_file = tmp_path / "k"
    key_file.write_text("sk-file\n")
    monkeypatch.setenv("TEST_LLM_KEY", "sk-env")
    profile = ContextualProfile(api_key_env="TEST_LLM_KEY", api_key_file=str(key_file))
    assert resolve_api_key(profile) == "sk-file"


def test_key_falls_back_to_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-env")
    profile = ContextualProfile(
        api_key_env="TEST_LLM_KEY", api_key_file=str(tmp_path / "missing")
    )
    assert resolve_api_key(profile) == "sk-env"


def test_remote_endpoint_without_key_is_unavailable(monkeypatch):
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    profile = ContextualProfile(
        backend="openai",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="TEST_LLM_KEY",
    )
    with pytest.raises(TransformUnavailable):
        make_backend(profile, timeout_s=5.0)


def test_local_endpoint_needs_no_key():
    profile = ContextualProfile(backend="openai", base_url="http://127.0.0.1:8890/v1")
    backend = make_backend(profile, timeout_s=5.0)
    assert backend is not None


def test_anthropic_without_key_is_unavailable(monkeypatch):
    monkeypatch.delenv("NOPE_KEY", raising=False)
    profile = ContextualProfile(backend="anthropic", api_key_env="NOPE_KEY")
    with pytest.raises(TransformUnavailable):
        make_backend(profile, timeout_s=5.0)


# ── prompt assembly / Transformer ────────────────────────────────────────────


def test_build_user_message_placeholders():
    msg = build_user_message(ScreenContext(), "hello world")
    assert "class=(unknown)" in msg
    assert "PRIMARY SELECTION:\n(empty)" in msg
    assert msg.rstrip().endswith("hello world")


class FakeBackend:
    def __init__(self, reply="OK"):
        self.reply = reply
        self.calls = []

    def complete(self, system, messages, *, model, max_tokens):
        self.calls.append(
            {
                "system": system,
                "messages": messages,
                "user": messages[-1]["content"],
                "model": model,
            }
        )
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _make_transformer(monkeypatch, backend, ctx=None):
    cfg = ContextualConfig()
    monkeypatch.setattr(transform_mod, "make_backend", lambda *a, **k: backend)
    monkeypatch.setattr(
        transform_mod, "capture_context", lambda **k: ctx or ScreenContext()
    )
    return Transformer(cfg)


def test_transformer_threads_context_and_cleans(monkeypatch):
    backend = FakeBackend(reply="<think>x</think>Polished text.")
    ctx = ScreenContext(window_class="vesktop", window_title="#general")
    tr = _make_transformer(monkeypatch, backend, ctx)
    out = tr.transform("polish text")
    assert out == "Polished text."
    call = backend.calls[0]
    assert "dictation post-processor" in call["system"]
    assert "class=vesktop" in call["user"]
    assert call["model"] == "qwen3.5-9b"  # default local profile


def test_transformer_wraps_backend_errors(monkeypatch):
    tr = _make_transformer(monkeypatch, FakeBackend(reply=RuntimeError("boom")))
    with pytest.raises(TransformError):
        tr.transform("hi")


def test_transformer_empty_output_is_error(monkeypatch):
    tr = _make_transformer(monkeypatch, FakeBackend(reply="<think>only</think>"))
    with pytest.raises(TransformError):
        tr.transform("hi")


def test_transformer_rejects_unknown_profile():
    cfg = ContextualConfig(profile="ghost")
    with pytest.raises(TransformUnavailable):
        Transformer(cfg)


# ── OpenRouter reasoning exclusion ───────────────────────────────────────────


def test_openrouter_gets_reasoning_exclude(monkeypatch):
    from wldictate.transform import OpenAICompatBackend

    captured = {}

    def fake_post(self, body):
        captured.clear()
        captured.update(body)
        return {"choices": [{"message": {"content": "out"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(OpenAICompatBackend, "_post", fake_post)
    b = OpenAICompatBackend("https://openrouter.ai/api/v1", "k", 5.0)
    assert b.complete("s", [], model="m", max_tokens=10) == "out"
    assert captured["reasoning"] == {"exclude": True}
    assert b._url == "https://openrouter.ai/api/v1/chat/completions"
    assert b._headers == {"Authorization": "Bearer k"}

    b = OpenAICompatBackend("http://127.0.0.1:8890/v1/", "", 5.0)
    b.complete("s", [], model="m", max_tokens=10)
    assert "reasoning" not in captured
    assert b._url == "http://127.0.0.1:8890/v1/chat/completions"
    assert b._headers == {}  # local server: no key sent
    assert captured["messages"][0] == {"role": "system", "content": "s"}


# ── preamble/label stripping ─────────────────────────────────────────────────


def test_clean_strips_announcement_preambles():
    # The exact in-the-wild failure: Chinese translation announced with a label.
    assert (
        _clean_output("这是中文翻译：它最终并五十年前已经分裂的China.")
        == "它最终并五十年前已经分裂的China."
    )
    assert _clean_output("Here is the translation: Bonjour tout le monde.") == (
        "Bonjour tout le monde."
    )
    assert _clean_output("Translation: Hola.") == "Hola."
    assert _clean_output("Sure, here you go: The fixed sentence.") == (
        "The fixed sentence."
    )
    assert _clean_output("以下是翻译：你好。") == "你好。"
    assert _clean_output("Rewritten version: Better words.") == "Better words."


def test_clean_preserves_legitimate_colons():
    # Dictated content that happens to contain colons must survive.
    assert _clean_output("Note: buy milk tomorrow") == "Note: buy milk tomorrow"
    assert _clean_output("TODO: fix the login bug") == "TODO: fix the login bug"
    assert _clean_output("Meeting at 3:30 pm works for me") == (
        "Meeting at 3:30 pm works for me"
    )
    assert _clean_output("Dear team: the release slips a week.") == (
        "Dear team: the release slips a week."
    )


def test_clean_never_strips_to_nothing():
    # An output that IS just a label-looking string stays rather than vanishing.
    assert _clean_output("Translation:") == "Translation:"


# ── Anthropic prompt caching + prewarm ───────────────────────────────────────


def test_anthropic_system_blocks_carry_cache_control():
    from wldictate.transform import AnthropicBackend

    blocks = AnthropicBackend._system_blocks("SYS")
    assert blocks == [
        {"type": "text", "text": "SYS", "cache_control": {"type": "ephemeral"}}
    ]


def test_anthropic_user_content_splits_prefix_and_transcript():
    from wldictate.transform import AnthropicBackend

    blocks = AnthropicBackend.user_content("PREFIX\nTRANSCRIPT:\n", "hello", None)
    assert blocks[0]["text"] == "PREFIX\nTRANSCRIPT:\n"
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert blocks[1] == {"type": "text", "text": "hello"}
    # Prewarm shape (no transcript): the prefix block alone — its bytes are
    # identical to the real request's first block, so the cache prefix holds.
    warm = AnthropicBackend.user_content("PREFIX\nTRANSCRIPT:\n", "", None)
    assert warm == blocks[:1]


def test_anthropic_prewarm_sends_zero_max_tokens(monkeypatch):
    from wldictate.transform import AnthropicBackend

    sent = []
    monkeypatch.setattr(
        AnthropicBackend, "_post", lambda self, body: sent.append(body) or {}
    )
    backend = AnthropicBackend("key", 5.0)
    backend.prewarm("SYS", [{"role": "user", "content": "ctx"}], model="claude-x")
    kw = sent[0]
    assert kw["max_tokens"] == 0  # prefill-only: writes the cache, no output
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kw["model"] == "claude-x"
    assert backend._headers["anthropic-version"] == AnthropicBackend.API_VERSION


def test_anthropic_complete_and_stream_parse_replies(monkeypatch):
    from wldictate.httpclient import HttpError
    from wldictate.transform import AnthropicBackend, TransformTruncated

    reply = {
        "content": [
            {"type": "thinking", "thinking": "x"},
            {"type": "text", "text": "Hi."},
        ],
        "stop_reason": "end_turn",
    }
    monkeypatch.setattr(AnthropicBackend, "_post", lambda self, body: reply)
    backend = AnthropicBackend("key", 5.0)
    assert backend.complete("s", [], model="m", max_tokens=5) == "Hi."
    reply["stop_reason"] = "max_tokens"
    with pytest.raises(TransformTruncated):
        backend.complete("s", [], model="m", max_tokens=5)

    def delta(text):
        return (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": text},
            },
        )

    events = [
        ("message_start", {"type": "message_start"}),
        delta("Hel"),
        ("ping", {"type": "ping"}),
        delta("lo"),
        (
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        ),
    ]
    monkeypatch.setattr(AnthropicBackend, "_stream", lambda self, body: iter(events))
    assert list(backend.complete_stream("s", [], model="m", max_tokens=5)) == [
        "Hel",
        "lo",
    ]

    events[-1] = (
        "message_delta",
        {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}},
    )
    with pytest.raises(TransformTruncated):
        list(backend.complete_stream("s", [], model="m", max_tokens=5))

    events[:] = [("error", {"type": "error", "error": {"message": "overloaded"}})]
    with pytest.raises(HttpError, match="overloaded"):
        list(backend.complete_stream("s", [], model="m", max_tokens=5))


def test_prewarm_and_real_request_share_identical_prefix(monkeypatch):
    """The whole point: everything before the transcript must be
    byte-identical between the prewarm and the real request."""
    from wldictate.config import ContextualConfig
    from wldictate.transform import Transformer
    import wldictate.transform as tm

    class Recorder:
        is_local = True

        def __init__(self):
            self.contents = []

        @staticmethod
        def user_content(prefix, transcript, screenshot):
            return [{"prefix": prefix, "transcript": transcript}]

        def prewarm(self, system, messages, *, model):
            self.contents.append(messages[-1]["content"])

        def complete(self, system, messages, *, model, max_tokens):
            self.contents.append(messages[-1]["content"])
            return "ok"

    cfg = ContextualConfig()
    cfg.app_hints = {"vesktop": "casual"}
    rec = Recorder()
    monkeypatch.setattr(tm, "make_backend", lambda *a, **k: rec)
    ctx = tm.ScreenContext(window_class="vesktop", selection="sel")
    tr = Transformer(cfg)
    tr.prewarm(ctx)
    tr.transform("the words", context=ctx)
    warm, real = rec.contents
    assert warm[0]["prefix"] == real[0]["prefix"]
    assert warm[0]["transcript"] == ""
    assert real[0]["transcript"] == "the words"
    assert "APP GUIDANCE: casual" in real[0]["prefix"]
    assert real[0]["prefix"].endswith("TRANSCRIPT:\n")


# ── max_tokens truncation must fail loudly, never apply a cut-off rewrite ────


def _fake_openai_backend(monkeypatch, reply=None, chunks=None):
    from wldictate.transform import OpenAICompatBackend

    def fake_stream(self, body):
        assert body.get("stream") is True
        return iter(chunks or [])

    monkeypatch.setattr(OpenAICompatBackend, "_post", lambda self, body: reply)
    monkeypatch.setattr(OpenAICompatBackend, "_stream", fake_stream)
    return OpenAICompatBackend("http://127.0.0.1:8890/v1", "", 5.0)


def _chunk(content=None, finish=None):
    return {"choices": [{"delta": {"content": content}, "finish_reason": finish}]}


def test_openai_complete_raises_on_length_finish(monkeypatch):
    from wldictate.transform import TransformTruncated

    reply = {
        "choices": [{"message": {"content": "cut off mid-"}, "finish_reason": "length"}]
    }
    b = _fake_openai_backend(monkeypatch, reply=reply)
    with pytest.raises(TransformTruncated):
        b.complete("s", [], model="m", max_tokens=10)


def test_openai_stream_raises_on_length_finish(monkeypatch):
    from wldictate.transform import TransformTruncated

    chunks = [_chunk("Hello "), _chunk("wor"), _chunk(finish="length")]
    b = _fake_openai_backend(monkeypatch, chunks=chunks)
    got = []
    with pytest.raises(TransformTruncated):
        for delta in b.complete_stream("s", [], model="m", max_tokens=10):
            got.append(delta)
    assert got == ["Hello ", "wor"]  # deltas still streamed before the raise


def test_openai_stream_ok_on_stop_finish(monkeypatch):
    chunks = [{"choices": []}, _chunk("Complete."), _chunk(finish="stop")]
    b = _fake_openai_backend(monkeypatch, chunks=chunks)
    assert list(b.complete_stream("s", [], model="m", max_tokens=10)) == ["Complete."]
