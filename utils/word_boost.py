"""Prototype: decode-time word boosting for Parakeet TDT (onnx-asr).

Idea (NeMo "phrase boosting" / context biasing): phrases become paths in a
token trie. During greedy TDT decoding, a token that extends a prefix of a
boosted phrase that is currently matched (or starts one) gets a bonus added
to its logit before the argmax. The decision only ever compares scores at
the current step, so "subtracting the bonus when the path is left" is
implicit: bonuses are never accumulated into a hypothesis score, and the
matcher state is simply reset when an emitted token does not continue a
phrase. Blank emissions leave the matcher state alone.

``two_stage`` follows NeMo GPU-PB: if the model's own argmax is blank, blank
is kept (boosting never invents a token where the model heard nothing);
otherwise the boosted scores pick among all tokens.

Hook: ``onnx_asr.asr._AsrWithTransducerDecoding._decoding`` (a numpy loop
over the decoder+joiner session). :func:`install` rebinds it on one loaded
model instance; the package is not modified.

Not wired into the app. See docs/word-boosting.md.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from types import MethodType
from typing import Any

import numpy as np

MAX_VARIANTS = 24  # tokenizations kept per phrase spelling
EXTRA_TOKENS = 1  # allow tokenizations this many tokens longer than minimal


def _log_softmax_at(logits: np.ndarray, idx: int) -> float:
    m = float(logits.max())
    return float(logits[idx] - m - np.log(np.exp(logits - m).sum()))


def tokenizations(text: str, pieces: dict[str, int]) -> list[list[int]]:
    """Token-id sequences spelling ``text`` with vocabulary pieces (shortest
    plus up to ``EXTRA_TOKENS`` longer), as the model may split a rare word
    several ways."""
    n = len(text)
    longest = max(len(p) for p in pieces)
    best = [10**9] * (n + 1)
    best[n] = 0
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, min(n, i + longest) + 1):
            if text[i:j] in pieces:
                best[i] = min(best[i], 1 + best[j])
    if best[0] >= 10**9:
        return []
    limit = best[0] + EXTRA_TOKENS
    out: list[list[int]] = []

    def walk(i: int, acc: list[int]) -> None:
        if len(out) >= MAX_VARIANTS or len(acc) + best[i] > limit:
            return
        if i == n:
            out.append(list(acc))
            return
        for j in range(min(n, i + longest), i, -1):
            tid = pieces.get(text[i:j])
            if tid is not None:
                acc.append(tid)
                walk(j, acc)
                acc.pop()

    walk(0, [])
    return out


@dataclass
class BoostTrie:
    """Token trie over boosted phrases."""

    children: list[dict[int, int]] = field(default_factory=lambda: [{}])

    def add(self, ids: list[int]) -> None:
        node = 0
        for t in ids:
            nxt = self.children[node].get(t)
            if nxt is None:
                self.children.append({})
                nxt = len(self.children) - 1
                self.children[node][t] = nxt
            node = nxt

    @classmethod
    def build(cls, phrases: Iterable[str], vocab: dict[int, str]) -> BoostTrie:
        pieces = {tok: i for i, tok in vocab.items() if tok and not tok.startswith("<")}
        trie = cls()
        for phrase in phrases:
            for spelling in {phrase, phrase.lower(), phrase[:1].upper() + phrase[1:]}:
                for ids in tokenizations(" " + spelling.strip(), pieces):
                    trie.add(ids)
        return trie

    def advance(self, active: set[int], token: int) -> set[int]:
        """Matcher states after emitting ``token`` (root is always implied)."""
        nxt = {self.children[n][token] for n in active if token in self.children[n]}
        root = self.children[0].get(token)
        if root is not None:
            nxt.add(root)
        return nxt

    def bonuses(
        self, active: set[int], weight: float, start_scale: float
    ) -> dict[int, float]:
        out = {t: weight * start_scale for t in self.children[0]}
        for n in active:
            for t in self.children[n]:
                out[t] = weight
        return out


def boosted_decoding(
    self: Any, encoder_out: np.ndarray, encoder_out_lens: np.ndarray, /, **kwargs: Any
) -> Iterator[tuple[list[int], list[int], list[float] | None, list[int]]]:
    """Drop-in for ``_AsrWithTransducerDecoding._decoding`` with a bonus."""
    trie: BoostTrie = self._boost_trie
    weight: float = self._boost_weight
    start_scale: float = self._boost_start
    two_stage: bool = self._boost_two_stage
    need_logprobs = kwargs.get("need_logprobs")
    for enc, enc_len in zip(encoder_out, encoder_out_lens, strict=True):
        state = self._create_state()
        tokens: list[int] = []
        stamps: list[int] = []
        ends: list[int] = []
        logprobs: list[float] = []
        active: set[int] = set()
        t = emitted = 0
        while t < min(enc_len, enc.shape[0]):
            logits, step, new_state = self._decode(tokens, state, enc[t])
            biased = logits
            bonus = trie.bonuses(active, weight, start_scale)
            if bonus:
                biased = logits.copy()
                biased[list(bonus)] += np.fromiter(bonus.values(), dtype=np.float32)
            token = int(logits.argmax())
            if token != self._blank_idx or not two_stage:
                token = int(biased.argmax())
            if token != self._blank_idx:
                state = new_state
                tokens.append(token)
                stamps.append(t)
                ends.append(t + (1 if step < 0 else step))
                emitted += 1
                active = trie.advance(active, token)
                if need_logprobs:
                    logprobs.append(_log_softmax_at(logits, token))
            if step > 0:
                t += step
                emitted = 0
            elif token == self._blank_idx or emitted == self._max_tokens_per_step:
                t += 1
                emitted = 0
        yield tokens, stamps, logprobs if need_logprobs else None, ends


def install(
    model: Any,
    phrases: list[str],
    weight: float = 3.0,
    start_scale: float = 1.0,
    two_stage: bool = False,
) -> BoostTrie:
    """Boost ``phrases`` on a model from ``onnx_asr.load_model`` (adapters
    share the one ``asr`` object, so ``with_timestamps()`` copies are
    covered). ``weight`` 0 or no phrases restores the stock loop."""
    asr = model.asr
    if not hasattr(asr, "_stock_decoding"):
        asr._stock_decoding = asr._decoding
    trie = BoostTrie.build(phrases, asr._vocab)
    if not phrases or weight <= 0:
        asr._decoding = asr._stock_decoding
        return trie
    asr._boost_trie, asr._boost_weight, asr._boost_start = trie, weight, start_scale
    asr._boost_two_stage = two_stage
    asr._decoding = MethodType(boosted_decoding, asr)
    return trie
