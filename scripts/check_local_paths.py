#!/usr/bin/env python3
"""Fail if tracked or staged files contain hardcoded local user-home paths.

Usage:
  python3 scripts/check_local_paths.py           # scan all git-tracked files
  python3 scripts/check_local_paths.py --staged  # scan staged changes (pre-commit)

Optional local-only blocklist (never committed):
  Add one case-insensitive substring per line to `<git-common-dir>/forbidden_strings`.
"""

from __future__ import annotations

import argparse
import bisect
import os
import re
import subprocess
import sys
from pathlib import Path

# The trailing separator is optional on purpose. `HOME=/Users/alice`,
# `--home /Users/alice`, `"path": "/Users/alice"` and `C:\Users\bob` are the most
# common leak shapes, and requiring a trailing `/` or `\` used to miss all of them.
#
# Because the separator is now optional, the allowlist lookahead below must accept
# *any* non-name character rather than only `/` or end-of-line. Otherwise
# `--remap-path-prefix=/home/runner=/home` (GitHub Actions' own runner home) would
# stop being allowlisted and the check would fail on the release workflow itself.
_NAME_CONTINUES = r"(?![A-Za-z0-9._-])"
_ALLOW_END = _NAME_CONTINUES  # name must end here, whatever follows

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "macOS home path",
        re.compile(
            r"(?<![A-Za-z0-9_.-])/Users/"
            r"(?!(?:user|username|yourname|your-user|example|Shared|runner)" + _ALLOW_END + r")"
            r"[A-Za-z0-9][A-Za-z0-9._-]*"
            r"(?:/|(?![A-Za-z0-9._-]))"
        ),
    ),
    (
        "Windows home path",
        re.compile(
            r"(?i)(?<![A-Za-z0-9_.-])[A-Z]:\\Users\\"
            r"(?!(?:user|username|yourname|Public|Default)" + _ALLOW_END + r")"
            r"[A-Za-z0-9][A-Za-z0-9._-]*"
            r"(?:\\|(?![A-Za-z0-9._-]))"
        ),
    ),
    (
        "Linux home path",
        re.compile(
            r"(?<![A-Za-z0-9_.-])/home/"
            r"(?!(?:user|username|yourname|pi|runner|ubuntu|ci|dev)" + _ALLOW_END + r")"
            r"[A-Za-z0-9][A-Za-z0-9._-]*"
            r"(?:/|(?![A-Za-z0-9._-]))"
        ),
    ),
]

# Files allowed to mention generic regexes/examples in their own source
SELF_PATHS = {"scripts/check_local_paths.py"}

# Binary files cannot contain a meaningful text path; decoding them as UTF-8 with
# errors="ignore" only produces mojibake that can false-positive, and scanning a
# 1.7 MB sqlite on every commit is pure cost.
_BINARY_SNIFF_BYTES = 8000


def git_output(args: list[str]) -> bytes:
    return subprocess.check_output(["git", *args])


def looks_binary(data: bytes) -> bool:
    """git's own heuristic: a NUL byte in the first 8000 bytes means binary."""
    return b"\x00" in data[:_BINARY_SNIFF_BYTES]


def newline_offsets(text: str) -> list[int]:
    """Sorted byte offsets of every '\\n', so line lookup is O(log n) not O(n)."""
    return [m.start() for m in re.finditer("\n", text)]


def line_of(offsets: list[int], index: int) -> int:
    return bisect.bisect_right(offsets, index) + 1


def load_local_forbidden_strings() -> list[str]:
    try:
        common_dir = Path(git_output(["rev-parse", "--git-common-dir"]).decode().strip())
    except (subprocess.CalledProcessError, OSError):
        return []
    blocklist = common_dir / "forbidden_strings"
    if not blocklist.is_file():
        return []
    terms: list[str] = []
    for raw in blocklist.read_text(encoding="utf-8", errors="ignore").splitlines():
        term = raw.strip()
        if term and not term.startswith("#"):
            terms.append(term.lower())
    return terms


def list_files(staged: bool) -> list[str]:
    if staged:
        raw = git_output(["diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"])
    else:
        raw = git_output(["ls-files", "-z"])
    return [p.decode("utf-8", errors="surrogateescape") for p in raw.split(b"\x00") if p]


def read_file_bytes(rel_path: str, staged: bool) -> bytes:
    if staged:
        return git_output(["show", f":{rel_path}"])
    return Path(rel_path).read_bytes()


def main() -> int:
    parser = argparse.ArgumentParser(description="Check repo for hardcoded local user paths.")
    parser.add_argument("--staged", action="store_true", help="Check staged git index contents only.")
    args = parser.parse_args()

    try:
        repo_root = Path(git_output(["rev-parse", "--show-toplevel"]).decode().strip())
    except (subprocess.CalledProcessError, OSError) as exc:
        print(
            f"ERROR: not inside a git work tree, or git is unavailable: {exc}",
            file=sys.stderr,
        )
        return 2
    os.chdir(repo_root)

    local_terms = load_local_forbidden_strings()
    files = list_files(args.staged)
    violations: list[str] = []
    scanned = 0
    skipped_binary = 0

    for rel_path in files:
        if rel_path in SELF_PATHS:
            continue
        try:
            data = read_file_bytes(rel_path, args.staged)
        except (OSError, subprocess.CalledProcessError):
            continue

        if looks_binary(data):
            skipped_binary += 1
            continue
        scanned += 1

        text = data.decode("utf-8", errors="ignore")
        offsets = newline_offsets(text)

        for label, regex in PATTERNS:
            for match in regex.finditer(text):
                line_no = line_of(offsets, match.start())
                violations.append(f"{rel_path}:{line_no}: matched {label}")

        if local_terms:
            lower = text.lower()
            for term in local_terms:
                # Report every occurrence, not just the first: a single leak is a
                # blocker, but knowing there are 40 of them changes the cleanup.
                start = lower.find(term)
                while start != -1:
                    line_no = line_of(offsets, start)
                    violations.append(
                        f"{rel_path}:{line_no}: matched local forbidden_strings entry"
                    )
                    start = lower.find(term, start + len(term))

    if violations:
        print("ERROR: Hardcoded local path or forbidden personal string detected:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    scope = "staged files" if args.staged else f"{scanned} tracked text files"
    print(f"OK: no hardcoded local paths found across {scope} ({skipped_binary} binary files skipped).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
