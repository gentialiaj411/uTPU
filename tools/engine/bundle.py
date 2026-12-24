"""Write a model bundle for the C++ engine: header, lookup tables, then the exact byte image the FPGA streams.

    python tools/engine/bundle.py --model 260k --kv-bits 8 --output build/engine/260k_kv8.utpu
    python tools/engine/bundle.py --model 15m --vocab-keep tools/vocabprune/idmaps/idmap_8192.json --output build/engine/15m_8192_kv4.utpu

The image comes from tools/decode/pack_decode_image.py, so the engine and the board run from the same bytes.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "decode")]
from pack_decode_image import load_export_15m, pack  # noqa: E402

MAGIC = b"UTPUMDL1"
LUTS = ROOT / "firmware" / "host" / "numerics_v2" / "luts" / "luts.json"
CONTEXT = {"260k": 512, "15m": 256}   # the models' own limits; the board uses 64 and 128
# Order is the file format: ModelParams in engine/src/model.hpp. MAX_SEQ and KV_BITS are not in the image parameters.
FIELDS = ("D", "H", "NL", "NH", "NKV", "HS", "VOCAB", "MAX_SEQ", "KV_BITS",
          "CLS4", "WQ4", "WK4", "WV4", "WO4", "W14", "W34", "W24",
          "EMB_SCALE_BASE", "LAYERS_BASE", "IMAGE_BYTES",
          "GFB", "NORM_MULT", "NORM_SHIFT", "EPS",
          "SILU_MULT", "SILU_SHIFT", "SWIGLU_MULT", "SWIGLU_SHIFT", "SCORE_MULT", "SCORE_SHIFT")


def bundle_bytes(export: dict, kv_bits: int, max_seq: int) -> bytes:
    image, params = pack(export)
    params |= {"MAX_SEQ": max_seq, "KV_BITS": kv_bits}
    luts = json.loads(LUTS.read_text(encoding="utf-8"))
    entries = max_seq * params["HS"] // 2

    def table(name: str, dtype: str, count: int) -> bytes:
        values = np.asarray(luts[name]["values"], dtype=np.int64).reshape(-1)
        if values.size < count:
            raise ValueError(f"{name} has {values.size} entries, need {count}")
        return values[:count].astype(dtype).tobytes()

    return b"".join([MAGIC, struct.pack(f"<{len(FIELDS)}q", *(params[f] for f in FIELDS)),
                     table(f"rope_cos_q15_h{params['HS']}", "<i2", entries), table(f"rope_sin_q15_h{params['HS']}", "<i2", entries),
                     table("sigmoid_q15", "<u2", 1025), table("exp_q15", "<u2", 1025), image])


def load_export(model: str, vocab_keep: Path | None = None) -> dict:
    if model == "260k":
        from harness import load_runtime_260k
        export = load_runtime_260k()[0]
    else:
        export = load_export_15m()
    if vocab_keep:
        from tools.vocabprune.core import prune_export
        export = prune_export(export, json.loads(vocab_keep.read_text(encoding="utf-8"))["kept_original_ids"])
    return export


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=tuple(CONTEXT), required=True)
    parser.add_argument("--kv-bits", type=int, choices=(4, 8), default=4)
    parser.add_argument("--max-seq", type=int, help="context length (default: the model's own)")
    parser.add_argument("--vocab-keep", type=Path, help="id map from tools/vocabprune/idmaps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = bundle_bytes(load_export(args.model, args.vocab_keep), args.kv_bits, args.max_seq or CONTEXT[args.model])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    print(f"{args.output}: {len(data):,} bytes")


if __name__ == "__main__":
    main()
