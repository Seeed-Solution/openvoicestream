"""Verify that all non-archive VOXEDGE_VERSION pins match server/requirements.txt."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS_PATH = ROOT / "server" / "requirements.txt"
CI_WORKFLOW_PATH = ROOT / ".github" / "workflows" / "ci.yml"
BUILD_WHEEL_SCRIPT_PATH = ROOT / "scripts" / "build_voxedge_wheel.sh"
DEVELOP_DOC_PATH = ROOT / "DEVELOP.md"

_REQ_PIN_RE = re.compile(r"^\s*voxedge==([0-9A-Za-z._+-]+)\b")
_ARG_PIN_RE = re.compile(r"^\s*ARG\s+VOXEDGE_VERSION=([0-9A-Za-z._+-]+)\s*$")
_WHEEL_PIN_RE = re.compile(r"\bvoxedge-([0-9A-Za-z._+-]+)-py3-none-any\.whl\b")
_EXPECTED_VERSION_RE = re.compile(
    r'^\s*EXPECTED_VERSION=["\']?([0-9A-Za-z._+-]+)["\']?\s*$'
)
_CI_VOXEDGE_RE = re.compile(r"\bvoxedge==([0-9A-Za-z._+-]+)\b")


def parse_authoritative_voxedge_version(requirements_text: str) -> str:
    """Return the single authoritative `voxedge==<ver>` pin from requirements text."""
    matches: list[str] = []
    for raw_line in requirements_text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        match = _REQ_PIN_RE.match(line)
        if match:
            matches.append(match.group(1))
    if len(matches) != 1:
        raise AssertionError(
            f"Expected exactly 1 voxedge== pin in server/requirements.txt, found {matches!r}"
        )
    return matches[0]


def collect_dockerfile_voxedge_pins(dockerfile_text: str) -> list[tuple[int, str, str]]:
    """Return (lineno, kind, version) for all active VOXEDGE_VERSION / wheel pins."""
    findings: list[tuple[int, str, str]] = []
    for lineno, raw_line in enumerate(dockerfile_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        arg_match = _ARG_PIN_RE.match(stripped)
        if arg_match:
            findings.append((lineno, "ARG VOXEDGE_VERSION", arg_match.group(1)))
            continue
        for wheel_match in _WHEEL_PIN_RE.finditer(stripped):
            ver = wheel_match.group(1)
            if "$" in ver:
                continue
            findings.append((lineno, "wheel filename", ver))
    return findings


def iter_non_archive_dockerfiles(repo_root: Path = ROOT) -> list[Path]:
    """Return all tracked/active Dockerfiles excluding archive directories."""
    dockerfiles: list[Path] = []
    for base in (repo_root / "deploy" / "docker", repo_root / "agent"):
        if not base.exists():
            continue
        for path in sorted(base.rglob("Dockerfile*")):
            if not path.is_file():
                continue
            if "archive" in path.relative_to(repo_root).parts:
                continue
            dockerfiles.append(path)
    return dockerfiles


def parse_build_script_expected_version(script_text: str) -> str:
    """Return EXPECTED_VERSION from scripts/build_voxedge_wheel.sh."""
    matches: list[str] = []
    for raw_line in script_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _EXPECTED_VERSION_RE.match(stripped)
        if match:
            matches.append(match.group(1))
    if len(matches) != 1:
        raise AssertionError(
            f"Expected exactly 1 EXPECTED_VERSION in scripts/build_voxedge_wheel.sh, found {matches!r}"
        )
    return matches[0]


def collect_ci_voxedge_pins(ci_text: str) -> list[tuple[int, str]]:
    """Return (lineno, version) for all explicit `voxedge==<ver>` pins in ci.yml."""
    findings: list[tuple[int, str]] = []
    for lineno, raw_line in enumerate(ci_text.splitlines(), start=1):
        code = raw_line.split("#", 1)[0]
        for match in _CI_VOXEDGE_RE.finditer(code):
            findings.append((lineno, match.group(1)))
    return findings


def collect_develop_voxedge_pins(doc_text: str) -> list[tuple[int, str]]:
    """Return (lineno, version) for `ARG VOXEDGE_VERSION=<ver>` snippets in DEVELOP.md."""
    findings: list[tuple[int, str]] = []
    for lineno, raw_line in enumerate(doc_text.splitlines(), start=1):
        match = _ARG_PIN_RE.match(raw_line)
        if match:
            findings.append((lineno, match.group(1)))
    return findings


def test_non_archive_dockerfiles_match_authoritative_voxedge_version() -> None:
    expected = parse_authoritative_voxedge_version(
        REQUIREMENTS_PATH.read_text(encoding="utf-8")
    )
    dockerfiles = iter_non_archive_dockerfiles(ROOT)
    assert dockerfiles, "No non-archive Dockerfiles discovered"

    checked_pins = 0
    mismatches: list[str] = []
    for path in dockerfiles:
        pins = collect_dockerfile_voxedge_pins(path.read_text(encoding="utf-8"))
        for lineno, kind, actual in pins:
            checked_pins += 1
            if actual != expected:
                rel = path.relative_to(ROOT)
                mismatches.append(
                    f"{rel}:{lineno} ({kind}) has {actual!r}, expected {expected!r}"
                )

    assert checked_pins >= 7, f"Expected at least 7 Dockerfile VOXEDGE_VERSION pins, found {checked_pins}"
    assert not mismatches, "VOXEDGE_VERSION drift in non-archive Dockerfiles:\n" + "\n".join(mismatches)


def test_build_wheel_script_matches_authoritative_voxedge_version() -> None:
    expected = parse_authoritative_voxedge_version(
        REQUIREMENTS_PATH.read_text(encoding="utf-8")
    )
    actual = parse_build_script_expected_version(
        BUILD_WHEEL_SCRIPT_PATH.read_text(encoding="utf-8")
    )
    assert actual == expected, (
        f"scripts/build_voxedge_wheel.sh EXPECTED_VERSION={actual!r} != {expected!r}"
    )


def test_ci_workflow_matches_authoritative_voxedge_version() -> None:
    expected = parse_authoritative_voxedge_version(
        REQUIREMENTS_PATH.read_text(encoding="utf-8")
    )
    pins = collect_ci_voxedge_pins(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert pins, "Expected at least one voxedge== pin in .github/workflows/ci.yml"
    mismatches = [
        f".github/workflows/ci.yml:{lineno} has {ver!r}, expected {expected!r}"
        for lineno, ver in pins
        if ver != expected
    ]
    assert not mismatches, "\n".join(mismatches)


def test_develop_doc_matches_authoritative_voxedge_version() -> None:
    expected = parse_authoritative_voxedge_version(
        REQUIREMENTS_PATH.read_text(encoding="utf-8")
    )
    pins = collect_develop_voxedge_pins(DEVELOP_DOC_PATH.read_text(encoding="utf-8"))
    assert pins, "Expected ARG VOXEDGE_VERSION snippet in DEVELOP.md"
    mismatches = [
        f"DEVELOP.md:{lineno} has {ver!r}, expected {expected!r}"
        for lineno, ver in pins
        if ver != expected
    ]
    assert not mismatches, "\n".join(mismatches)


def test_parsers_detect_missing_or_drifted_pins() -> None:
    assert parse_authoritative_voxedge_version("fastapi>=0.1\nvoxedge==0.0.15a4 # pin\n") == "0.0.15a4"
    with pytest.raises(AssertionError):
        parse_authoritative_voxedge_version("# voxedge==0.0.15a4\nfastapi>=0.1\n")

    dockerfile_sample = (
        "# ARG VOXEDGE_VERSION=0.0.1a0\n"
        "ARG VOXEDGE_VERSION=0.0.15a3\n"
        "COPY deploy/wheels/voxedge-0.0.15a2-py3-none-any.whl /tmp/\n"
        'RUN wheel="/tmp/voxedge-${VOXEDGE_VERSION}-py3-none-any.whl"\n'
    )
    assert collect_dockerfile_voxedge_pins(dockerfile_sample) == [
        (2, "ARG VOXEDGE_VERSION", "0.0.15a3"),
        (3, "wheel filename", "0.0.15a2"),
    ]
    assert parse_build_script_expected_version('EXPECTED_VERSION="0.0.15a4"\n') == "0.0.15a4"
    assert collect_ci_voxedge_pins("uv pip install voxedge==0.0.15a1\n") == [(1, "0.0.15a1")]
    assert collect_develop_voxedge_pins("ARG VOXEDGE_VERSION=0.0.9a0\n") == [(1, "0.0.9a0")]
