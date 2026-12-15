"""Single authoritative read-only GGUF scanner for STQ1_0 vs Q2_0 type=42.

In 2026-04-29 Hy-MT1.5-1.8B-1.25bit.gguf, STQ1_0 tensors were encoded as
``ggml_type=42`` (42 bytes per 256 weights). Upstream llama.cpp PR #22836
(``1e411d8f``) assigns ``GGML_TYPE_Q2_0 = 42`` (18 bytes per 64 weights, i.e.
72 bytes per 256 weights) and ``GGML_TYPE_STQ1_0 = 43``.

This module inspects GGUF headers with strict bounds checks (file size,
dimension count, array nesting depth, and seek-based skipping for scalar arrays)
and distinguishes legacy STQ1_0 from legitimate Q2_0 using actual tensor byte
strides in the file.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
from typing import BinaryIO

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
LEGACY_STQ1_OR_Q2_0_TYPE = 42
TARGET_STQ1_TYPE = 43

_STQ1_BLOCK_ELEMS = 256
_STQ1_BLOCK_BYTES = 42
_Q2_0_BLOCK_ELEMS = 64
_Q2_0_BLOCK_BYTES = 18

_MAX_STRING_LEN = 16 * 1024 * 1024
_MAX_KV_COUNT = 1_000_000
_MAX_TENSOR_COUNT = 1_000_000
_MAX_TENSOR_DIMS = 16
_MAX_ARRAY_COUNT = 10_000_000
_MAX_ARRAY_DEPTH = 16

_SCALAR_SIZES: dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


@dataclass(frozen=True)
class GGUFScanResult:
    """Result of scanning a GGUF file for type=42 tensor layouts."""

    tensor_count: int
    alignment: int
    legacy_stq1_offsets: tuple[int, ...]
    valid_q2_0_count: int
    ambiguous_type42_count: int
    type43_count: int

    @property
    def legacy_stq1_count(self) -> int:
        return len(self.legacy_stq1_offsets)

    @property
    def is_mixed_or_ambiguous(self) -> bool:
        if self.ambiguous_type42_count > 0:
            return True
        if self.legacy_stq1_count > 0 and self.valid_q2_0_count > 0:
            return True
        return False


@dataclass(frozen=True)
class _TensorRecord:
    name: str
    n_elements: int
    ggml_type: int
    type_field_offset: int
    data_rel_offset: int


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _remaining_bytes(f: BinaryIO, file_size: int) -> int:
    return max(0, file_size - f.tell())


def _read_exact(f: BinaryIO, n: int, file_size: int) -> bytes:
    if n < 0 or n > _remaining_bytes(f, file_size):
        raise ValueError(
            f"Unexpected EOF in GGUF header (wanted {n} bytes, remaining {_remaining_bytes(f, file_size)})"
        )
    data = f.read(n)
    if len(data) != n:
        raise ValueError(f"Unexpected EOF in GGUF header (wanted {n} bytes, got {len(data)})")
    return data


def _skip_bytes(f: BinaryIO, n: int, file_size: int) -> None:
    if n < 0 or n > _remaining_bytes(f, file_size):
        raise ValueError(
            f"GGUF field exceeds file size (wanted {n} bytes, remaining {_remaining_bytes(f, file_size)})"
        )
    f.seek(n, os.SEEK_CUR)


def _read_u32(f: BinaryIO, file_size: int) -> int:
    return struct.unpack("<I", _read_exact(f, 4, file_size))[0]


def _read_u64(f: BinaryIO, file_size: int) -> int:
    return struct.unpack("<Q", _read_exact(f, 8, file_size))[0]


def _read_string(f: BinaryIO, file_size: int) -> str:
    length = _read_u64(f, file_size)
    if length > _MAX_STRING_LEN:
        raise ValueError(f"GGUF string length {length} exceeds limit {_MAX_STRING_LEN}")
    raw = _read_exact(f, length, file_size)
    return raw.decode("utf-8", errors="replace")


def _skip_string(f: BinaryIO, file_size: int) -> None:
    length = _read_u64(f, file_size)
    if length > _MAX_STRING_LEN:
        raise ValueError(f"GGUF string length {length} exceeds limit {_MAX_STRING_LEN}")
    _skip_bytes(f, length, file_size)


def _read_alignment_kv(f: BinaryIO, value_type: int, file_size: int) -> int:
    if value_type == 4:  # UINT32
        val = _read_u32(f, file_size)
    elif value_type == 5:  # INT32
        val = struct.unpack("<i", _read_exact(f, 4, file_size))[0]
    elif value_type == 10:  # UINT64
        val = _read_u64(f, file_size)
    elif value_type == 11:  # INT64
        val = struct.unpack("<q", _read_exact(f, 8, file_size))[0]
    else:
        _skip_gguf_value(f, value_type, file_size, depth=0)
        return 32
    if val < 1 or (val & (val - 1)) != 0 or val > 1024 * 1024:
        raise ValueError(f"Invalid general.alignment value: {val}")
    return int(val)


def _skip_gguf_value(f: BinaryIO, value_type: int, file_size: int, *, depth: int) -> None:
    if depth > _MAX_ARRAY_DEPTH:
        raise ValueError(f"GGUF metadata array nesting depth exceeds {_MAX_ARRAY_DEPTH}")
    if value_type in _SCALAR_SIZES:
        _skip_bytes(f, _SCALAR_SIZES[value_type], file_size)
        return
    if value_type == 8:  # STRING
        _skip_string(f, file_size)
        return
    if value_type == 9:  # ARRAY
        elem_type = _read_u32(f, file_size)
        count = _read_u64(f, file_size)
        if count > _MAX_ARRAY_COUNT:
            raise ValueError(f"GGUF array count {count} exceeds limit {_MAX_ARRAY_COUNT}")
        if elem_type in _SCALAR_SIZES:
            _skip_bytes(f, count * _SCALAR_SIZES[elem_type], file_size)
            return
        for _ in range(count):
            _skip_gguf_value(f, elem_type, file_size, depth=depth + 1)
        return
    raise ValueError(f"Unsupported GGUF metadata value type: {value_type}")


def scan_gguf_stq1(model_path: str | Path) -> GGUFScanResult:
    """Read-only GGUF scan distinguishing legacy STQ1_0 (type=42) from valid Q2_0 (type=42)."""
    with open(model_path, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        magic = _read_exact(f, 4, file_size)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (magic={magic!r})")
        version = _read_u32(f, file_size)
        if version not in SUPPORTED_VERSIONS:
            raise ValueError(f"Unsupported GGUF version: {version}")

        tensor_count = _read_u64(f, file_size)
        if tensor_count > _MAX_TENSOR_COUNT:
            raise ValueError(f"GGUF tensor_count {tensor_count} exceeds limit {_MAX_TENSOR_COUNT}")

        kv_count = _read_u64(f, file_size)
        if kv_count > _MAX_KV_COUNT:
            raise ValueError(f"GGUF kv_count {kv_count} exceeds limit {_MAX_KV_COUNT}")

        alignment = 32
        for _ in range(kv_count):
            key = _read_string(f, file_size)
            val_type = _read_u32(f, file_size)
            if key == "general.alignment":
                alignment = _read_alignment_kv(f, val_type, file_size)
            else:
                _skip_gguf_value(f, val_type, file_size, depth=0)

        tensors: list[_TensorRecord] = []
        type43_count = 0
        for _ in range(tensor_count):
            name = _read_string(f, file_size)
            n_dims = _read_u32(f, file_size)
            if n_dims < 1 or n_dims > _MAX_TENSOR_DIMS:
                raise ValueError(f"Invalid GGUF tensor n_dims={n_dims} for {name!r}")
            dim_bytes = _read_exact(f, n_dims * 8, file_size)
            dims = struct.unpack(f"<{n_dims}Q", dim_bytes)
            n_elements = math.prod(dims)
            type_field_offset = f.tell()
            ggml_type = _read_u32(f, file_size)
            data_rel_offset = _read_u64(f, file_size)
            if ggml_type == TARGET_STQ1_TYPE:
                type43_count += 1
            tensors.append(
                _TensorRecord(
                    name=name,
                    n_elements=n_elements,
                    ggml_type=ggml_type,
                    type_field_offset=type_field_offset,
                    data_rel_offset=data_rel_offset,
                )
            )

        data_start = _align_up(f.tell(), alignment)
        if data_start > file_size:
            raise ValueError(
                f"GGUF data section start {data_start} exceeds file size {file_size}"
            )

    # Sort by data_rel_offset to compute actual tensor byte strides in the file.
    ordered = sorted(tensors, key=lambda t: t.data_rel_offset)
    legacy_offsets: list[int] = []
    valid_q2_0_count = 0
    ambiguous_count = 0

    for idx, rec in enumerate(ordered):
        if rec.ggml_type != LEGACY_STQ1_OR_Q2_0_TYPE:
            continue

        if data_start + rec.data_rel_offset > file_size:
            raise ValueError(
                f"Tensor {rec.name!r} offset {rec.data_rel_offset} exceeds file size {file_size}"
            )

        is_last = idx == len(ordered) - 1
        if not is_last:
            stride = ordered[idx + 1].data_rel_offset - rec.data_rel_offset
        else:
            stride = file_size - (data_start + rec.data_rel_offset)

        stq1_candidates: set[int] = set()
        if rec.n_elements > 0 and rec.n_elements % _STQ1_BLOCK_ELEMS == 0:
            raw_stq1 = (rec.n_elements // _STQ1_BLOCK_ELEMS) * _STQ1_BLOCK_BYTES
            stq1_candidates.add(_align_up(raw_stq1, alignment))
            if is_last:
                stq1_candidates.add(raw_stq1)

        q2_0_candidates: set[int] = set()
        if rec.n_elements > 0 and rec.n_elements % _Q2_0_BLOCK_ELEMS == 0:
            raw_q2_0 = (rec.n_elements // _Q2_0_BLOCK_ELEMS) * _Q2_0_BLOCK_BYTES
            q2_0_candidates.add(_align_up(raw_q2_0, alignment))
            if is_last:
                q2_0_candidates.add(raw_q2_0)

        matches_stq1 = stride in stq1_candidates
        matches_q2_0 = stride in q2_0_candidates

        if matches_stq1 and not matches_q2_0:
            legacy_offsets.append(rec.type_field_offset)
        elif matches_q2_0 and not matches_stq1:
            valid_q2_0_count += 1
        else:
            ambiguous_count += 1

    return GGUFScanResult(
        tensor_count=tensor_count,
        alignment=alignment,
        legacy_stq1_offsets=tuple(legacy_offsets),
        valid_q2_0_count=valid_q2_0_count,
        ambiguous_type42_count=ambiguous_count,
        type43_count=type43_count,
    )
