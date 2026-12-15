#!/usr/bin/env python3
"""Inspect or patch legacy STQ1_0 tensor type 42 -> 43 in a GGUF file.

Background:
  2026-04-29 Hy-MT1.5-1.8B-1.25bit.gguf encodes STQ1_0 tensors as ggml_type=42,
  whereas llama.cpp PR #22836 (1e411d8) assigns GGML_TYPE_Q2_0=42 and
  GGML_TYPE_STQ1_0=43. Only the 4-byte tensor type field in the GGUF header is
  updated; tensor offsets and weight bytes are untouched.

Usage:
  # Read-only check
  python3 scripts/patch_stq1_gguf.py --check /path/to/model.gguf

  # Write patched copy (does not touch source file)
  python3 scripts/patch_stq1_gguf.py /path/to/model.gguf -o /path/to/model-pr22836.gguf

  # Explicit in-place patch (only on writable copies, never on RO mounts)
  python3 scripts/patch_stq1_gguf.py --in-place /path/to/model.gguf
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import struct
import sys
from typing import BinaryIO, Optional

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
LEGACY_STQ1_TYPE = 42
TARGET_STQ1_TYPE = 43

_SCALAR_SIZES: dict[int, int] = {
    0: 1,
    1: 1,
    2: 2,
    3: 2,
    4: 4,
    5: 4,
    6: 4,
    7: 1,
    10: 8,
    11: 8,
    12: 8,
}


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValueError(f"Unexpected EOF (wanted {n} bytes, got {len(data)})")
    return data


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _skip_string(f: BinaryIO) -> None:
    length = _read_u64(f)
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Implausible GGUF string length: {length}")
    _read_exact(f, length)


def _skip_value(f: BinaryIO, value_type: int) -> None:
    if value_type in _SCALAR_SIZES:
        _read_exact(f, _SCALAR_SIZES[value_type])
        return
    if value_type == 8:
        _skip_string(f)
        return
    if value_type == 9:
        elem_type = _read_u32(f)
        count = _read_u64(f)
        if elem_type in _SCALAR_SIZES:
            _read_exact(f, count * _SCALAR_SIZES[elem_type])
            return
        for _ in range(count):
            _skip_value(f, elem_type)
        return
    raise ValueError(f"Unsupported GGUF metadata value type: {value_type}")


def find_legacy_stq1_type_offsets(path: Path) -> tuple[int, list[int], int]:
    """Return ``(tensor_count, offsets_of_type_42, count_of_type_43)``."""
    offsets_42: list[int] = []
    count_43 = 0
    with path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (magic={magic!r})")
        version = _read_u32(f)
        if version not in SUPPORTED_VERSIONS:
            raise ValueError(f"Unsupported GGUF version: {version}")
        tensor_count = _read_u64(f)
        kv_count = _read_u64(f)

        for _ in range(kv_count):
            _skip_string(f)
            val_type = _read_u32(f)
            _skip_value(f, val_type)

        for _ in range(tensor_count):
            _skip_string(f)
            n_dims = _read_u32(f)
            _read_exact(f, n_dims * 8)
            type_offset = f.tell()
            ggml_type = _read_u32(f)
            _read_u64(f)  # data offset
            if ggml_type == LEGACY_STQ1_TYPE:
                offsets_42.append(type_offset)
            elif ggml_type == TARGET_STQ1_TYPE:
                count_43 += 1

    return tensor_count, offsets_42, count_43


def patch_gguf_file(src: Path, dst: Optional[Path] = None, *, in_place: bool = False) -> int:
    """Patch ``type=42 -> 43`` in ``src`` (either in-place or to ``dst``).

    Returns the number of tensors patched.
    """
    if in_place and dst is not None:
        raise ValueError("Specify either --in-place or --output, not both")
    if not in_place and dst is None:
        raise ValueError("Specify --output <path> or --in-place")

    _tensor_count, offsets_42, _count_43 = find_legacy_stq1_type_offsets(src)
    target = src if in_place else dst
    assert target is not None

    if not in_place:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)

    if not offsets_42:
        return 0

    packed_target = struct.pack("<I", TARGET_STQ1_TYPE)
    with target.open("r+b") as f:
        for off in offsets_42:
            f.seek(off)
            f.write(packed_target)
    return len(offsets_42)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check or patch STQ1_0 type 42 -> 43 in GGUF")
    parser.add_argument("input", type=Path, help="Input GGUF file path")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output GGUF file path")
    parser.add_argument("--in-place", action="store_true", help="Patch the input file in-place")
    parser.add_argument("--check", action="store_true", help="Only inspect header, do not write")
    args = parser.parse_args(argv)

    if not args.input.is_file():
        print(f"Error: file not found: {args.input}", file=sys.stderr)
        return 2

    try:
        tensor_count, offsets_42, count_43 = find_legacy_stq1_type_offsets(args.input)
    except ValueError as exc:
        print(f"Error: invalid GGUF file {args.input}: {exc}", file=sys.stderr)
        return 2

    if args.check:
        print(
            f"tensors={tensor_count} type_42={len(offsets_42)} type_43={count_43}"
        )
        return 1 if offsets_42 else 0

    if not args.in_place and args.output is None:
        print("Error: specify --output <path>, --in-place, or --check", file=sys.stderr)
        return 2

    patched = patch_gguf_file(args.input, args.output, in_place=args.in_place)
    target = args.input if args.in_place else args.output
    print(f"Patched {patched} tensors (42 -> 43) in {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
