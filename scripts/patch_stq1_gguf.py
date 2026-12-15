#!/usr/bin/env python3
"""Inspect or atomically patch legacy STQ1_0 tensor type 42 -> 43 in a GGUF file.

Background:
  2026-04-29 Hy-MT1.5-1.8B-1.25bit.gguf encodes STQ1_0 tensors as ggml_type=42
  (42 bytes / 256 weights), whereas llama.cpp PR #22836 (1e411d8f) assigns
  GGML_TYPE_Q2_0=42 (18 bytes / 64 weights) and GGML_TYPE_STQ1_0=43.

  Uses :mod:`server.core.gguf_stq1` to distinguish legacy STQ1_0 from valid Q2_0
  by actual tensor byte strides, refuses mixed/ambiguous layouts, refuses to
  overwrite an existing output file without ``--force``, and commits via a
  same-directory temporary file + read-only re-verification + ``os.replace``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from typing import Optional

from server.core.gguf_stq1 import TARGET_STQ1_TYPE, scan_gguf_stq1


def patch_gguf_file(
    src: Path,
    dst: Optional[Path] = None,
    *,
    in_place: bool = False,
    force: bool = False,
) -> int:
    """Atomically patch legacy STQ1_0 ``type=42 -> 43`` in ``src``.

    Returns the number of tensors patched. Leaves target untouched when no
    legacy STQ1_0 tensors are present.
    """
    if in_place and dst is not None:
        raise ValueError("Specify either --in-place or --output, not both")
    if not in_place and dst is None:
        raise ValueError("Specify --output <path> or --in-place")

    target = src if in_place else dst
    assert target is not None

    if not in_place and target.exists() and not force:
        raise FileExistsError(
            f"Output file already exists: {target} (pass --force to overwrite)"
        )

    scan = scan_gguf_stq1(src)
    if scan.is_mixed_or_ambiguous:
        raise ValueError(
            f"Refusing to patch {src}: mixed or ambiguous type=42 layout "
            f"(legacy_stq1={scan.legacy_stq1_count}, valid_q2_0={scan.valid_q2_0_count}, "
            f"ambiguous={scan.ambiguous_type42_count})"
        )

    if scan.legacy_stq1_count == 0:
        return 0

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".patch_stq1_", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        shutil.copyfile(src, tmp_path)
        packed_target = struct.pack("<I", TARGET_STQ1_TYPE)
        with tmp_path.open("r+b") as f:
            for off in scan.legacy_stq1_offsets:
                f.seek(off)
                f.write(packed_target)
            f.flush()
            os.fsync(f.fileno())

        # Re-verify the temporary file before atomic replace.
        verify = scan_gguf_stq1(tmp_path)
        if verify.legacy_stq1_count != 0 or verify.is_mixed_or_ambiguous:
            raise RuntimeError(
                f"Post-patch verification failed on {tmp_path}: {verify}"
            )

        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return scan.legacy_stq1_count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check or patch STQ1_0 type 42 -> 43 in GGUF")
    parser.add_argument("input", type=Path, help="Input GGUF file path")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output GGUF file path")
    parser.add_argument("--in-place", action="store_true", help="Patch the input file in-place")
    parser.add_argument("--force", action="store_true", help="Allow overwriting existing --output file")
    parser.add_argument("--check", action="store_true", help="Only inspect header, do not write")
    args = parser.parse_args(argv)

    if not args.input.is_file():
        print(f"Error: file not found: {args.input}", file=sys.stderr)
        return 2

    try:
        scan = scan_gguf_stq1(args.input)
    except (OSError, ValueError) as exc:
        print(f"Error: invalid GGUF file {args.input}: {exc}", file=sys.stderr)
        return 2

    if args.check:
        print(
            f"tensors={scan.tensor_count} legacy_stq1={scan.legacy_stq1_count} "
            f"valid_q2_0={scan.valid_q2_0_count} ambiguous={scan.ambiguous_type42_count} "
            f"type_43={scan.type43_count}"
        )
        if scan.legacy_stq1_count > 0 or scan.is_mixed_or_ambiguous:
            return 1
        return 0

    if not args.in_place and args.output is None:
        print("Error: specify --output <path>, --in-place, or --check", file=sys.stderr)
        return 2

    try:
        patched = patch_gguf_file(
            args.input, args.output, in_place=args.in_place, force=args.force
        )
    except (FileExistsError, ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    target = args.input if args.in_place else args.output
    if patched == 0:
        print(f"No legacy STQ1_0 tensors found in {args.input}; nothing written.")
    else:
        print(f"Patched {patched} tensors (42 -> 43) in {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
