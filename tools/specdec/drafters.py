"""Drafters for the speculation study. Each one guesses the next tokens from the text accepted so far, and nothing else.

propose(tokens, count) returns [(token, confidence)], at most count long. Tokens are ids of the 8,192-token vocabulary.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "engine")]
from tools.llama2c.tokenizer import Tokenizer  # noqa: E402
from tools.vocabprune.core import fast_encode  # noqa: E402

BOS = 1
STOP = (1, 2)          # the model writes BOS between stories, so either one ends the text


class Text:
    """Text <-> ids of the pruned vocabulary."""

    def __init__(self, tokenizer: Tokenizer, idmap: dict):
        self.tokenizer, self.idmap = tokenizer, idmap
        kept = idmap["original_to_compact"]        # a dropped token is spelled out byte by byte, as utpu_chat.py does
        self._ids = [[kept[t]] if kept[t] >= 0 else [kept[b + 3] for b in piece] for t, piece in enumerate(tokenizer.vocab)]
        self._bytes = []
        for original in idmap["kept_original_ids"]:
            self._bytes.append(b"" if original in STOP else tokenizer.decode_piece(-1, original))

    def _encode(self, text: str) -> list[int]:
        return [i for token in fast_encode(self.tokenizer, text) for i in self._ids[token]]

    def encode_story(self, text: str) -> list[int]:
        return [BOS, *self._encode(text)]

    def encode_continuation(self, text: str) -> list[int]:
        """Encode text that follows other text. The tokenizer puts a space in front of whatever it is given."""
        if text.startswith(" "):
            return self._encode(text[1:]) if len(text) > 1 else [self.space]
        ids = self._encode("\n" + text)
        return ids[2:]                     # drop the added space and the newline, which never merges with its neighbours

    @property
    def space(self) -> int:
        return int(self.idmap["original_to_compact"][self.tokenizer.lookup[b" "]])

    def token_bytes(self, token: int) -> bytes:
        return self._bytes[token]

    def decode(self, tokens) -> str:
        """The text of a sequence that starts with BOS, without the space the tokenizer added."""
        raw = b"".join(self._bytes[t] for t in tokens)
        return raw.removeprefix(b" ").decode("utf-8", errors="ignore")


class ContextCopy:
    """Find the latest earlier place where the last n tokens occurred, and copy what followed. Longest n first."""
    name = "context copy"

    def __init__(self, longest: int = 4):
        self.longest = longest

    def next(self, tokens):
        for n in range(min(self.longest, len(tokens) - 1), 0, -1):
            tail = tokens[-n:]
            for i in range(len(tokens) - n - 1, -1, -1):
                if tokens[i:i + n] == tail:
                    return tokens[i + n], n / (self.longest + 1)
        return None

    def propose(self, tokens, count):
        return chain(self.next, tokens, count)


def chain(next_token, tokens, count):
    text, out = list(tokens), []
    while len(out) < count:
        guess = next_token(text)
        if guess is None:
            break
        out.append((int(guess[0]), float(guess[1])))
        text.append(int(guess[0]))
    return out


class NgramTable:
    """Most frequent next token after the last n tokens, longest n first, from a fixed table built ahead of time."""
    BITS = 13          # ids are below 8,192, so four of them fit in one 64-bit key

    def __init__(self, stories, order: int, minimum: int = 2, name: str | None = None):
        """order counts the predicted token too: 2 is a bigram table, 5 looks at the last four tokens."""
        if not 2 <= order <= 5:
            raise ValueError("order must be 2 to 5")
        self.order, self.minimum, self.name = order, minimum, name or f"{order}-gram table"
        flat = np.concatenate([np.asarray(s, dtype=np.int64) for s in stories])
        starts = np.cumsum([0] + [len(s) for s in stories])[:-1]
        offset = np.arange(flat.size) - np.repeat(starts, [len(s) for s in stories])
        self.tokens, self.levels = int(flat.size), {}
        for n in range(1, order):
            at = np.flatnonzero(offset >= n)
            key = np.zeros(at.size, dtype=np.int64)
            for back in range(n, 0, -1):
                key = (key << self.BITS) | flat[at - back]
            self.levels[n] = self._best(key, flat[at])
        self.entries = sum(level[0].size for level in self.levels.values())

    @staticmethod
    def _best(key, following):
        order = np.lexsort((following, key))
        key, following = key[order], following[order]
        new = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]) | (following[1:] != following[:-1])])
        count = np.diff(np.r_[new, key.size])
        key, following = key[new], following[new]
        best = np.lexsort((following, -count, key))          # per key: highest count, then lowest id
        first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        pick = best[first]
        return key[pick], following[pick], count[pick], np.add.reduceat(count, first)

    def next(self, tokens):
        for n in range(min(self.order - 1, len(tokens)), 0, -1):
            key = 0
            for token in tokens[-n:]:
                key = (key << self.BITS) | int(token)
            keys, following, count, total = self.levels[n]
            i = int(np.searchsorted(keys, key))
            if i < keys.size and keys[i] == key and (total[i] >= self.minimum or n == 1):
                return int(following[i]), count[i] / (total[i] + 1)
        return None

    def propose(self, tokens, count):
        return chain(self.next, tokens, count)


class TinyModel:
    """stories260K on the host, restarted from the accepted text. Its 512-token vocabulary is different, so its guesses are
    turned into text and encoded again. A guess whose text matches but whose tokens differ is rejected, as on the board."""
    name = "260K model"
    LIMIT = 48         # small tokens written per call

    def __init__(self, engine, tokenizer: Tokenizer, text: Text, scale: float):
        self.engine, self.tokenizer, self.text, self.scale = engine, tokenizer, text, scale
        self.fed, self.forwards = [], 0
        self.pieces = [b"" if i in STOP else tokenizer.decode_piece(-1, i) for i in range(len(tokenizer.vocab))]

    def _feed(self, ids):
        """Make ids the engine's context, keeping the part it already holds. Returns the logits after the last one."""
        same = 0
        for a, b in zip(self.fed, ids):
            if a != b:
                break
            same += 1
        same = min(same, len(ids) - 1)
        self.engine.truncate(same)
        logits = None
        for begin in range(same, len(ids), 16):
            logits = self.engine.forward(ids[begin:begin + 16])[1][-1]
        self.forwards += len(ids) - same
        self.fed = list(ids)
        return logits

    def propose(self, tokens, count):
        ids = [BOS, *fast_encode(self.tokenizer, self.text.decode(tokens))]
        if len(ids) + self.LIMIT > self.engine.max_seq:
            return []
        logits, raw, ends, probabilities, ready = self._feed(ids), b"", [], [], 0
        for _ in range(self.LIMIT):
            best = int(np.argmax(logits))
            if best in STOP:
                ready = len(raw)
                break
            piece = self.pieces[best]
            if piece.startswith(b" ") and raw:              # a new word begins, so everything before it is final
                ready = len(raw)
                if len(self.text.encode_continuation(raw.decode("utf-8", errors="ignore"))) >= count:
                    break
            shifted = (logits - logits[best]) * self.scale
            raw += piece
            ends.append(len(raw))
            probabilities.append(1.0 / float(np.exp(shifted).sum()))
            logits = self._feed([*self.fed, best])
        if not ready:
            return []
        out, position, used = [], 0, 0
        for token in self.text.encode_continuation(raw[:ready].decode("utf-8", errors="ignore"))[:count]:
            begin, position = position, position + len(self.text.token_bytes(token))
            confidence = 1.0
            while used < len(ends) and (ends[used - 1] if used else 0) < position:
                confidence *= probabilities[used]
                used += 1
            out.append((token, confidence))
        return out


class Calibrated:
    """Turns a drafter's own confidence into a measured acceptance rate, using a separate set of prompts."""
    BINS = 12

    def __init__(self, drafter, sequences, prompt_lengths):
        self.drafter, self.name = drafter, drafter.name
        score, right = [], []
        for tokens, start in zip(sequences, prompt_lengths):
            for position in range(start, len(tokens)):
                guess = drafter.propose(tokens[:position], 1)
                if guess:
                    score.append(guess[0][1])
                    right.append(guess[0][0] == tokens[position])
        score, right = np.asarray(score), np.asarray(right, dtype=float)
        self.edges = np.unique(np.quantile(score, np.linspace(0, 1, self.BINS + 1)[1:-1]))
        where = np.searchsorted(self.edges, score, side="right")
        rate = np.array([(right[where == b].sum() + 1) / ((where == b).sum() + 2) for b in range(self.edges.size + 1)])
        self.rate = np.maximum.accumulate(rate)

    def propose(self, tokens, count):
        return [(token, float(self.rate[np.searchsorted(self.edges, c, side="right")]))
                for token, c in self.drafter.propose(tokens, count)]


class Best:
    """Ask several calibrated drafters for each token and take the one most likely to be right."""

    def __init__(self, drafters, name: str):
        self.drafters, self.name = drafters, name

    def propose(self, tokens, count):
        text, out, pending = list(tokens), [], [[] for _ in self.drafters]
        while len(out) < count:
            for i, drafter in enumerate(self.drafters):
                if not pending[i]:
                    pending[i] = drafter.propose(text, count - len(out))
            heads = [p[0] for p in pending if p]
            if not heads:
                break
            token, confidence = max(heads, key=lambda g: g[1])
            out.append((token, confidence))
            text.append(token)
            pending = [p[1:] if p and p[0][0] == token else [] for p in pending]   # wrong path: ask again
        return out
