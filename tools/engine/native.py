"""Python access to the C++ engine. Build it first: cmake -S engine -B build/engine && cmake --build build/engine"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_I32P = ctypes.POINTER(ctypes.c_int32)


def library_path() -> Path:
    if os.environ.get("UTPU_ENGINE_LIB"):
        return Path(os.environ["UTPU_ENGINE_LIB"])
    return ROOT / "build" / "engine" / {"win32": "utpu.dll", "darwin": "libutpu_c.dylib"}.get(sys.platform, "libutpu_c.so")


def load_library() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(library_path()))
    c = ctypes
    for name, result, args in (
        ("utpu_last_error", c.c_char_p, []),
        ("utpu_open", c.c_void_p, [c.c_char_p, c.c_char_p, c.c_int, c.c_int]),
        ("utpu_close", None, [c.c_void_p]),
        ("utpu_vocab", c.c_int, [c.c_void_p]),
        ("utpu_max_seq", c.c_int, [c.c_void_p]),
        ("utpu_position", c.c_int, [c.c_void_p]),
        ("utpu_kernels", c.c_char_p, [c.c_void_p]),
        ("utpu_forward", c.c_int, [c.c_void_p, _I32P, c.c_int, _I32P, _I32P]),
        ("utpu_truncate", c.c_int, [c.c_void_p, c.c_int]),
        ("utpu_drafter_open", c.c_void_p, [c.c_char_p]),
        ("utpu_drafter_close", None, [c.c_void_p]),
        ("utpu_drafter_propose", c.c_int, [c.c_void_p, _I32P, c.c_int, c.c_int, _I32P, c.POINTER(c.c_double)]),
        ("utpu_drafter_min_chance", c.c_double, [c.c_void_p, c.c_int]),
        ("utpu_vocabulary_open", c.c_void_p, [c.c_char_p]),
        ("utpu_vocabulary_close", None, [c.c_void_p]),
        ("utpu_vocabulary_encode", c.c_int, [c.c_void_p, c.c_char_p, _I32P, c.c_int]),
        ("utpu_vocabulary_decode", c.c_int, [c.c_void_p, _I32P, c.c_int, c.c_char_p, c.c_int]),
        ("utpu_rshift_rne", c.c_int64, [c.c_int64, c.c_uint]),
        ("utpu_div_rne", c.c_int64, [c.c_int64, c.c_int64]),
        ("utpu_div_const", c.c_int64, [c.c_int64, c.c_uint32]),
        ("utpu_isqrt_shifted", c.c_uint64, [c.c_uint64, c.c_uint]),
    ):
        function = getattr(lib, name)
        function.restype, function.argtypes = result, args
    return lib


class Engine:
    def __init__(self, bundle: Path, kernels: str = "auto", threads: int = 1, max_batch: int = 16):
        self._lib = load_library()
        self._handle = self._lib.utpu_open(str(bundle).encode(), kernels.encode(), threads, max_batch)
        if not self._handle:
            raise RuntimeError(self._lib.utpu_last_error().decode())
        self.vocab = self._lib.utpu_vocab(self._handle)
        self.max_seq = self._lib.utpu_max_seq(self._handle)
        self.kernels = self._lib.utpu_kernels(self._handle).decode()

    @property
    def position(self) -> int:
        return self._lib.utpu_position(self._handle)

    def _check(self, status: int) -> None:
        if status:
            raise RuntimeError(self._lib.utpu_last_error().decode())

    def forward(self, tokens) -> tuple[np.ndarray, np.ndarray]:
        """Append tokens in one pass over the weights; returns (argmax [n], logits [n, vocab])."""
        ids = np.ascontiguousarray(tokens, dtype=np.int32).reshape(-1)
        best, logits = np.empty(ids.size, np.int32), np.empty((ids.size, self.vocab), np.int32)
        self._check(self._lib.utpu_forward(self._handle, ids.ctypes.data_as(_I32P), ids.size,
                                           best.ctypes.data_as(_I32P), logits.ctypes.data_as(_I32P)))
        return best, logits

    def truncate(self, position: int) -> None:
        self._check(self._lib.utpu_truncate(self._handle, position))

    def close(self) -> None:
        if self._handle:
            self._lib.utpu_close(self._handle)
            self._handle = None

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class _Handle:
    """Something opened from a file through utpu_<kind>_open and closed with utpu_<kind>_close."""
    kind = ""

    def __init__(self, path: Path):
        self._lib = load_library()
        self._handle = getattr(self._lib, f"utpu_{self.kind}_open")(str(path).encode())
        if not self._handle:
            raise RuntimeError(self._lib.utpu_last_error().decode())

    def _check(self, result: int) -> int:
        if result < 0:
            raise RuntimeError(self._lib.utpu_last_error().decode())
        return result

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            getattr(self._lib, f"utpu_{self.kind}_close")(self._handle)


class Drafter(_Handle):
    """The guess table of engine/src/drafter.cpp, with the interface of tools/specdec/drafters.py."""
    kind = "drafter"

    def propose(self, tokens, count: int) -> list[tuple[int, float]]:
        text = np.ascontiguousarray(tokens, dtype=np.int32)
        out, chances = np.empty(count, np.int32), (ctypes.c_double * count)()
        n = self._check(self._lib.utpu_drafter_propose(self._handle, text.ctypes.data_as(_I32P), text.size, count,
                                                       out.ctypes.data_as(_I32P), chances))
        return [(int(out[i]), chances[i]) for i in range(n)]

    def min_chance(self, tokens_per_pass: int) -> float:
        return self._lib.utpu_drafter_min_chance(self._handle, tokens_per_pass)


class Vocabulary(_Handle):
    """Text to token ids and back, engine/src/vocabulary.cpp."""
    kind = "vocabulary"

    def encode(self, text: bytes) -> list[int]:
        out = np.empty(len(text) * 4 + 8, np.int32)        # a character is at most four tokens, plus "begin" and a space
        n = self._check(self._lib.utpu_vocabulary_encode(self._handle, text, out.ctypes.data_as(_I32P), out.size))
        return out[:n].tolist()

    def decode(self, tokens) -> bytes:
        ids = np.ascontiguousarray(tokens, dtype=np.int32)
        size = self._check(self._lib.utpu_vocabulary_decode(self._handle, ids.ctypes.data_as(_I32P), ids.size, None, 0))
        out = ctypes.create_string_buffer(size + 1)
        self._lib.utpu_vocabulary_decode(self._handle, ids.ctypes.data_as(_I32P), ids.size, out, size)
        return out.raw[:size]
