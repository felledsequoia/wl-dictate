"""Parity for transform part 4 (docs/rust-port-harness.md): backend request
bodies, reply and stream parsing, key resolution and backend choice, Rust
vs the Python reference, over random (often malformed) replies."""

from __future__ import annotations

import random

from tests.py_reference import transform as ref
from wldictate import transform
from wldictate.config import ContextualProfile

_VALS = [None, "", "x", "length", "max_tokens", "stop", 0, 1, [], {}, [1], {"a": 1}]


def _val(rng, depth=0):
    if depth < 2 and rng.random() < 0.3:
        return rng.choice(
            [
                {"message": {"content": _val(rng, 2)}, "finish_reason": _val(rng, 2)},
                {"type": "text", "text": _val(rng, 2)},
                [_val(rng, depth + 1) for _ in range(rng.randrange(3))],
            ]
        )
    return rng.choice(_VALS + ["hé🙂", "text", "text_delta", "error"])


def _openai_reply(rng):
    choice = rng.choice(
        [
            {"message": {"content": rng.choice(["hi", "", None, 5])}},
            {"message": None, "finish_reason": rng.choice(["length", "stop", None])},
            {"finish_reason": "length", "message": {"content": "cut"}},
            None,
            {},
            _val(rng),
        ]
    )
    return rng.choice(
        [{"choices": [choice]}, {"choices": []}, {}, {"choices": _val(rng)}, _val(rng)]
    )


def _anthropic_reply(rng):
    blocks = [
        rng.choice(
            [
                {"type": "text", "text": rng.choice(["a", "b é", ""])},
                {"type": "text"},
                {"type": "thinking", "thinking": "t"},
                {"type": "text", "text": 5},
                _val(rng),
            ]
        )
        for _ in range(rng.randrange(4))
    ]
    reply = {
        "content": blocks,
        "stop_reason": rng.choice(["end_turn", "max_tokens", None]),
    }
    return rng.choice([reply, reply, {}, {"content": _val(rng)}, _val(rng)])


def _openai_chunk(rng):
    choice = rng.choice(
        [
            {"delta": {"content": rng.choice(["a", "b ", "", None])}},
            {"delta": {}, "finish_reason": rng.choice(["length", "stop", None, ""])},
            {"delta": None},
            _val(rng),
        ]
    )
    return rng.choice(
        [
            {"choices": [choice]},
            {"choices": [choice]},
            {"choices": []},
            {"error": rng.choice([{"message": "boom"}, "bad", "", None])},
            _val(rng),
        ]
    )


def _anthropic_event(rng):
    data = rng.choice(
        [
            {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": "a"},
            },
            {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": ""},
            },
            {"type": "content_block_delta", "delta": {"type": "input_json_delta"}},
            {"type": "content_block_delta", "delta": None},
            {
                "type": "message_delta",
                "delta": {"stop_reason": rng.choice(["max_tokens", "end_turn", None])},
            },
            {"type": "message_delta"},
            {
                "type": "error",
                "error": rng.choice([{"message": "over"}, {"x": 1}, None, "s"]),
            },
            {"delta": {"type": "text_delta", "text": "e"}},
            {"type": "ping"},
            _val(rng),
        ]
    )
    event = rng.choice([None, "content_block_delta", "error", "message_delta", "ping"])
    return event, data


def _outcome(fn):
    try:
        out = fn()
        if not isinstance(out, str | type(None)):
            out = list(out) if hasattr(out, "__next__") else out
        return ("ok", out)
    except BaseException as e:  # noqa: BLE001 - compare any failure
        return ("raised", type(e).__name__, str(e))


def _drive(mod, seed, monkeypatch):
    rng = random.Random(seed)
    anthropic = rng.random() < 0.5
    stream = rng.random() < 0.5
    url = rng.choice(
        ["https://openrouter.ai/api/v1/", "http://127.0.0.1:8890/v1", "http://x"]
    )
    key = rng.choice(["", "k"])
    sent: list = []
    if stream:
        events = [
            _anthropic_event(rng) if anthropic else (None, _openai_chunk(rng))
            for _ in range(rng.randrange(6))
        ]
    else:
        reply = _anthropic_reply(rng) if anthropic else _openai_reply(rng)
    messages = [{"role": "user", "content": rng.choice(["u", ["blk"]])}]
    max_tokens = rng.choice([0, 1, 400])

    cls = mod.AnthropicBackend if anthropic else mod.OpenAICompatBackend
    b = cls(key, 5.0) if anthropic else cls(url, key, 5.0)

    def post(self, body):
        sent.append(body)
        return reply

    def stream_fn(self, body):
        sent.append(body)
        for ev, data in events:
            yield (ev, data) if anthropic else data

    with monkeypatch.context() as m:
        m.setattr(cls, "_post", post)
        m.setattr(cls, "_stream", stream_fn)
        if stream:
            out = _outcome(
                lambda: b.complete_stream(
                    "SYS", messages, model="m", max_tokens=max_tokens
                )
            )
        else:
            out = _outcome(
                lambda: b.complete("SYS", messages, model="m", max_tokens=max_tokens)
            )
        warm = _outcome(lambda: b.prewarm("SYS", messages, model="m"))
    attrs = (b.is_local, b._headers, getattr(b, "_url", None))
    return out, warm, sent, attrs


def test_backends_match_reference(monkeypatch):
    raised = truncated = 0
    for seed in range(6000):
        got = _drive(transform, seed, monkeypatch)
        want = _drive(ref, seed, monkeypatch)
        assert got == want, seed
        raised += got[0][0] == "raised"
        truncated += got[0][1:2] == ("TransformTruncated",)
    assert raised > 300 and truncated > 100


def test_user_content_matches_reference():
    rng = random.Random(3)
    for _ in range(500):
        shot = rng.choice(
            [None, b"", bytes(rng.randrange(256) for _ in range(rng.randrange(9)))]
        )
        args = (rng.choice(["P\n", "", "é"]), rng.choice(["t", ""]), shot)
        for name in ("OpenAICompatBackend", "AnthropicBackend"):
            assert getattr(transform, name).user_content(*args) == getattr(
                ref, name
            ).user_content(*args)
    assert transform.AnthropicBackend._system_blocks(
        "S"
    ) == ref.AnthropicBackend._system_blocks("S")


def test_keys_and_backend_choice_match_reference(tmp_path, monkeypatch):
    rng = random.Random(5)
    files = {
        "": None,
        "missing": tmp_path / "missing.key",
        "blank": tmp_path / "blank.key",
        "good": tmp_path / "good.key",
        "dir": tmp_path,
    }
    files["blank"].write_text("  \n")
    files["good"].write_text("  sk-file\r\n")
    for _ in range(600):
        f = rng.choice(list(files))
        env = rng.choice(["", "WLD_TEST_KEY", "WLD_UNSET_KEY"])
        monkeypatch.setenv("WLD_TEST_KEY", rng.choice(["", " sk-env ", "x"]))
        monkeypatch.delenv("WLD_UNSET_KEY", raising=False)
        profile = ContextualProfile(
            backend=rng.choice(["openai", "anthropic", "other"]),
            base_url=rng.choice(
                ["http://127.0.0.1:1/v1", "http://localhost", "https://x/v1", ""]
            ),
            model="m",
            api_key_env=env,
            api_key_file=str(files[f]) if files[f] else "",
        )

        def run(mod):
            key = _outcome(lambda: mod.resolve_api_key(profile))
            try:
                b = mod.make_backend(profile, 5.0)
                made = (type(b).__name__, b.is_local, b._headers)
            except mod.TransformUnavailable as e:
                made = ("unavailable", str(e))
            return key, made

        assert run(transform) == run(ref)
