"""Parity for worker part 4 (docs/rust-port-harness.md): ``run()`` (the
startup sequence and the tray command loop), Rust vs the Python reference,
over random configs and command scripts with load/pre-open/transform
failures, stuck sessions and voice-stopped sessions."""

from __future__ import annotations

import io
import json
import random
import threading
import time
from types import SimpleNamespace

from tests.py_reference import worker as ref
from wldictate import worker
from wldictate.config import Config
from wldictate.transform import TransformUnavailable


class _Boom(RuntimeError):
    pass


def _script(rng: random.Random) -> list[str]:
    lines = []
    for _ in range(rng.randrange(1, 9)):
        k = rng.random()
        if k < 0.45:
            cmd = {"cmd": "start", "mode": rng.choice(["standard", "contextual"])}
            if rng.random() < 0.5:
                cmd["device"] = rng.choice([1, 2])
            if rng.random() < 0.5:
                cmd["device_name"] = rng.choice(["C920", "MG-XU", ""])
            lines.append(json.dumps(cmd))
        elif k < 0.75:
            lines.append('{"cmd": "stop"}')
        elif k < 0.9:
            lines.append(json.dumps({"cmd": rng.choice(["wake_on", "wake_off"])}))
        else:
            lines.append(rng.choice(["garbage", "", '{"cmd": "dance"}']))
    if rng.random() < 0.7:
        lines.append('{"cmd": "quit"}')
    return [line + "\n" for line in lines]


class _Env:
    def __init__(self, seed: int) -> None:
        r = self.r = random.Random(seed)
        self.lines = _script(r)
        self.contextual = r.random() < 0.6
        self.engine = r.choice(["parakeet", "parakeet", "parakeet-batch", "cloud"])
        self.loaded_engine = (
            None if r.random() < 0.1 else r.choice([self.engine, "whisper"])
        )
        self.persistent = r.random() < 0.5
        self.mic_name = r.choice(["", "C920"])
        self.preopen_fails = r.random() < 0.3
        self.transform_fails = r.random() < 0.3
        self.notify_fails = r.random() < 0.5
        # Per session: "wait" (until stopped), "end" (voice stop), "stuck".
        self.sessions = [r.choice(["wait", "wait", "end", "stuck"]) for _ in range(9)]
        self.release = threading.Event()  # frees stuck sessions at the end


def _install(mod, m, env: _Env, log: list, threads: list):
    def rec(*e):
        log.append(e)

    cfg = Config()
    cfg.engine = env.engine
    cfg.contextual.enabled = env.contextual
    cfg.audio.persistent_capture = env.persistent
    cfg.input_device, cfg.input_device_name = 4, env.mic_name
    cfg.warnings = ["w1"] if env.r.random() < 0.3 else []
    m.setattr(mod.Config, "load", staticmethod(lambda: cfg))
    m.setattr(mod, "_emit", lambda ev, **kw: rec("emit", ev, kw))
    m.setattr(mod, "_log", lambda msg: rec("log", msg))
    m.setattr(mod, "_pin_gpu", lambda c: rec("pin_gpu"))
    m.setattr(mod, "_resolve_by_name", lambda n, f: rec("resolve", n, f) or 40 + len(n))
    m.setattr(mod, "session_join_timeout", lambda c: 0.05)
    m.setattr(
        "wldictate.hardware.autoselect_profile",
        lambda c: ["note"] if env.contextual else [],
    )
    loaded = SimpleNamespace(live_decodes=True, device="cpu")

    def load_engine(c):
        rec("load_engine", c.engine)
        return (loaded if env.loaded_engine else None), env.loaded_engine or c.engine

    m.setattr(mod, "_load_engine", load_engine)

    class Managed:
        def __init__(self, loader, idle_unload_s, live_decodes, log):
            rec("managed", idle_unload_s, live_decodes)

        def adopt(self, t):
            rec("adopt")

        def maybe_unload(self):
            pass

        def touch(self):
            rec("touch")

    m.setattr(mod, "ManagedTranscriber", Managed)

    class Captures:
        def __init__(self, persistent):
            rec("captures", persistent)

        def acquire(self, d, n):
            rec("acquire", d, n)
            if env.preopen_fails:
                raise _Boom("mic busy")

        def shutdown(self):
            rec("captures.shutdown")

    m.setattr(mod, "_CaptureManager", Captures)

    class HandsFree:
        def __init__(self, cfg, acquire, on_wake, log, error):
            rec("handsfree")

        def set_enabled(self, on):
            rec("wake", on)

        def session_spotter(self):
            return "spotter"

        def idle_tick(self):
            pass

        def pause(self):
            rec("pause")
            return False

    m.setattr(mod, "HandsFreeController", HandsFree)

    def transformer(c):
        rec("transformer")
        if env.transform_fails:
            raise TransformUnavailable("no key")
        return "llm"

    m.setattr(mod, "Transformer", transformer)

    def notify(msg):
        rec("notify", msg)
        if env.notify_fails:
            raise _Boom("no notifier")

    m.setattr("wldictate.notify.notify", notify)

    def session(kind):
        def run(*args):
            stop = args[5]
            n = len(threads)
            behaviour = env.sessions[n % len(env.sessions)]
            rec(kind, n, args[3], args[4], args[6:] if kind == "live" else ())
            threads.append(behaviour)
            if behaviour == "wait":
                stop.wait()
            elif behaviour == "stuck":
                env.release.wait()

        return run

    m.setattr(mod, "_run_session", session("live"))
    m.setattr(mod, "run_batch_session", session("batch"))


class _Stdin:
    """Command lines, paced so the loop handles each before the next."""

    def __init__(self, lines):
        self.lines = lines

    def __iter__(self):
        for line in self.lines:
            time.sleep(0.03)
            yield line


def _drive(mod, seed: int, monkeypatch):
    env = _Env(seed)
    log: list = []
    threads: list = []
    with monkeypatch.context() as m:
        _install(mod, m, env, log, threads)
        m.setattr(mod.sys, "stdin", _Stdin(env.lines))
        done: list = []
        t = threading.Thread(target=lambda: done.append(mod.run()), daemon=True)
        t.start()
        t.join(5.0)
        env.release.set()
        if not done:  # no quit: EOF ends the loop
            t.join(5.0)
    return done, log


def test_run_matches_reference(monkeypatch):
    seen = set()
    for seed in range(120):
        got = _drive(worker, seed, monkeypatch)
        want = _drive(ref, seed, monkeypatch)
        assert got == want, seed
        seen.update(e[1] if e[0] == "emit" else e[0] for e in got[1])
        seen.update(str(e[1]) for e in got[1] if e[0] == "log")
    assert {"live", "batch", "touch", "notify", "error", "ready"} <= seen
    assert "start ignored: session already active" in seen
    assert any("pre-open failed" in s for s in seen)


def test_stdin_closed_exits_cleanly(monkeypatch):
    for mod in (worker, ref):
        env = _Env(1)
        env.lines = []
        log: list = []
        with monkeypatch.context() as m:
            _install(mod, m, env, log, [])
            m.setattr(mod.sys, "stdin", io.StringIO(""))
            assert mod.run() in (0, 1)
