"""Download and verify pinned llama2.c models, tokenizers, and eval slice."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "models" / "llama2c"
MANIFEST = Path(__file__).with_name("manifest.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, path: Path, byte_range: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    tmp = path.with_suffix(path.suffix + ".partial")
    request = urllib.request.Request(url, headers={"Range": byte_range} if byte_range else {})
    with urllib.request.urlopen(request) as response, tmp.open("wb") as output:
        if byte_range:
            begin, end = (int(item) for item in byte_range.removeprefix("bytes=").split("-"))
            expected = end - begin + 1
            payload = response.read(expected + 1)
            if len(payload) != expected:
                raise RuntimeError(f"server did not honor {byte_range}: received {len(payload)} bytes")
            output.write(payload)
        else:
            output.write(response.read())
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", metavar="PREFIX", help="fetch only paths starting with PREFIX, e.g. stories260K/; skips the eval slice")
    only = parser.parse_args().only
    spec = json.loads(MANIFEST.read_text(encoding="utf-8"))
    downloads = [item for item in spec["downloads"] if not only or item["path"].startswith(only)]
    if not downloads:
        parser.error(f"no pinned download starts with {only!r}")
    for item in downloads:
        path = OUT / item["path"]
        fetch(item["url"], path, item.get("range"))
        got = sha256(path)
        if item["sha256"] and got != item["sha256"]:
            raise RuntimeError(f"sha256 mismatch for {path}: {got}")
        print(f"{got}  {path.relative_to(ROOT)}")
    if only:
        return
    source = OUT / spec["eval_slice"]["source_path"]
    target = OUT / spec["eval_slice"]["path"]
    target.write_bytes(source.read_bytes()[: spec["eval_slice"]["bytes"]])
    got = sha256(target)
    if got != spec["eval_slice"]["sha256"]:
        raise RuntimeError(f"eval slice sha256 mismatch: {got}")
    print(f"{got}  {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
