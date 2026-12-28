"""Compile human-readable Chinese/English phrases for sherpa-onnx KWS."""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

_ASCII_LOWER_RE = re.compile(r"[a-z]+")


@dataclass(frozen=True)
class CompiledKeywords:
    phrases: tuple[str, ...]
    keywords: str


class PhraseCompiler:
    """Safe wrapper around ``sherpa-onnx-cli text2token``.

    The CLI, lexicon and token table are deployment assets.  No phrase is
    interpolated into a shell command: phrases travel only through a private
    input file and subprocess is invoked with an argv list.
    """

    def __init__(
        self,
        *,
        tokens: str,
        lexicon: str = "",
        bpe_model: str = "",
        cli: str = "sherpa-onnx-cli",
        tokens_type: str = "phone+ppinyin",
        timeout_s: float = 10.0,
    ) -> None:
        self.tokens = str(tokens)
        self.lexicon = str(lexicon)
        self.bpe_model = str(bpe_model)
        self.cli = str(cli)
        self.tokens_type = str(tokens_type)
        self.timeout_s = float(timeout_s)

    def _build_argv(self, raw_path: Path, out_path: Path) -> list[str]:
        tokens_type_lower = self.tokens_type.strip().lower()
        uses_bpe = "bpe" in tokens_type_lower
        argv = [
            self.cli,
            "text2token",
            "--tokens",
            self.tokens,
            "--tokens-type",
            self.tokens_type,
        ]
        if uses_bpe:
            if not self.bpe_model.strip():
                raise ValueError(
                    f"bpe_model is required when tokens_type={self.tokens_type!r}"
                )
            argv.extend(["--bpe-model", self.bpe_model])
        if (not uses_bpe) or (
            ("phone" in tokens_type_lower or "lexicon" in tokens_type_lower)
            and bool(self.lexicon.strip())
        ):
            argv.extend(["--lexicon", self.lexicon])
        argv.extend([str(raw_path), str(out_path)])
        return argv

    @staticmethod
    def normalise(phrases: Sequence[str]) -> tuple[str, ...]:
        clean: list[str] = []
        seen: set[str] = set()
        for phrase in phrases:
            value = " ".join(unicodedata.normalize("NFKC", str(phrase)).strip().split())
            if not value:
                continue
            if len(value) > 64:
                raise ValueError("each wake phrase must be at most 64 characters")
            if value not in seen:
                clean.append(value)
                seen.add(value)
            if len(clean) > 8:
                raise ValueError("at most 8 wake phrases are supported")
        if not clean:
            raise ValueError("at least one non-empty wake phrase is required")
        return tuple(clean)

    def compile(self, phrases: Sequence[str]) -> CompiledKeywords:
        normalised = self.normalise(phrases)
        compiled_lines: list[str] = []
        with tempfile.TemporaryDirectory(prefix="ovs-kws-") as tmp:
            os.chmod(tmp, 0o700)
            raw_path = Path(tmp) / "keywords.raw.txt"
            out_path = Path(tmp) / "keywords.txt"
            argv = self._build_argv(raw_path, out_path)
            # Compile one phrase at a time so:
            #  1) a single bad phrase can never be silently dropped or shift
            #     another phrase's @label (sherpa-onnx-cli drops failed lines),
            #  2) error messages identify the exact offending phrase.
            # Uppercase ASCII runs for lexicon/BPE lookup (en.phone and
            # GigaSpeech bpe.model are uppercase) while preserving the caller's
            # display label after @.
            for phrase in normalised:
                lookup = _ASCII_LOWER_RE.sub(lambda m: m.group(0).upper(), phrase)
                label = phrase.replace(" ", "_")
                raw_path.write_text(f"{lookup} @{label}\n", encoding="utf-8")
                os.chmod(raw_path, 0o600)
                if out_path.exists():
                    out_path.unlink()
                out_path.touch(mode=0o600)
                try:
                    proc = subprocess.run(
                        argv,
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_s,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise TimeoutError(
                        f"wake phrase compilation timed out after {self.timeout_s:.1f}s "
                        f"for {phrase!r}"
                    ) from exc
                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout or "unknown error").strip()
                    raise ValueError(
                        f"wake phrase compilation failed for {phrase!r}: {detail}"
                    )
                line = out_path.read_text(encoding="utf-8").strip()
                if not line:
                    raise ValueError(
                        f"wake phrase compiler produced no supported tokens for {phrase!r}"
                    )
                compiled_lines.append(line)
        return CompiledKeywords(normalised, "\n".join(compiled_lines) + "\n")
