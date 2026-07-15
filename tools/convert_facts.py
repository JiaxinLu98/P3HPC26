#!/usr/bin/env python3
"""Convert gdlog CSPA .facts files (TSV, two u32 columns) into flat
little-endian u32 .bin files consumed by the WebGPU port.

Usage:
    python convert_facts.py <facts_dir> <out_dir>
    # e.g. python convert_facts.py ../../gdlog-main/gdlog-main/data/cspa/httpd ../public/data/cspa/httpd
"""
import struct
import sys
from pathlib import Path

SENTINEL = 0xFFFFFFFF  # EMPTY_HASH_ENTRY — forbidden as a column value


def convert(src: Path, dst: Path) -> int:
    rows = 0
    with open(src) as f, open(dst, "wb") as out:
        for line in f:
            line = line.strip()
            if not line:
                continue
            a, b = line.split("\t")
            a, b = int(a), int(b)
            assert 0 <= a < SENTINEL and 0 <= b < SENTINEL, f"value out of u32 sentinel range: {line}"
            out.write(struct.pack("<II", a, b))
            rows += 1
    return rows


def main() -> None:
    facts_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("assign", "dereference"):
        src = facts_dir / f"{name}.facts"
        if src.read_text(errors="ignore").startswith("version https://git-lfs"):
            sys.exit(f"{src} is a git-lfs pointer, not real data — fetch it first (see fetch_data.sh)")
        rows = convert(src, out_dir / f"{name}.bin")
        print(f"{src} -> {out_dir / f'{name}.bin'}: {rows} rows")


if __name__ == "__main__":
    main()
