"""Opaque-box E2E test helpers for sculta-print (Python 3 stdlib + optional tiktoken)."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import pathlib
import re
import select
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
import zlib
from typing import Any, Callable

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
E2E_DIR = REPO_ROOT / "tests" / "e2e"
FIXTURES_DIR = E2E_DIR / "fixtures"
RESEARCH_DIR = REPO_ROOT / "research"
CRATES_DIR = REPO_ROOT / "crates"

BASELINE_SIZES = {
    "sculta": 1818160,
    "sculta-mcp": 1775040,
    "wasm": 786102,
}

EXPECTED_PRINTER_VOLUMES_MM: dict[str, tuple[float, float, float]] = {
    "bambu_a1_mini": (180.0, 180.0, 180.0),
    "bambu_a1": (256.0, 256.0, 256.0),
    "bambu_p1s": (256.0, 256.0, 256.0),
    "bambu_x1c": (256.0, 256.0, 256.0),
    "bambu_h2d_single": (325.0, 320.0, 325.0),
    "bambu_h2d_dual": (300.0, 320.0, 320.0),
    "prusa_mk4s": (250.0, 210.0, 220.0),
    "prusa_core_one": (250.0, 220.0, 270.0),
    "prusa_xl": (360.0, 360.0, 360.0),
    "voron_24_250": (250.0, 250.0, 250.0),
    "voron_24_300": (300.0, 300.0, 300.0),
    "voron_24_350": (350.0, 350.0, 350.0),
    "creality_k1c": (220.0, 220.0, 250.0),
    "creality_k2_plus": (350.0, 350.0, 350.0),
    "elegoo_mars_5_ultra": (153.36, 77.76, 165.0),
    "elegoo_saturn_4_ultra": (218.88, 122.88, 220.0),
    "formlabs_form_4": (200.0, 125.0, 210.0),
    "formlabs_fuse_1p": (165.0, 165.0, 300.0),
}

EXPECTED_PRINTER_TECH: dict[str, str] = {
    "bambu_a1_mini": "fdm",
    "bambu_a1": "fdm",
    "bambu_p1s": "fdm",
    "bambu_x1c": "fdm",
    "bambu_h2d_single": "fdm",
    "bambu_h2d_dual": "fdm",
    "prusa_mk4s": "fdm",
    "prusa_core_one": "fdm",
    "prusa_xl": "fdm",
    "voron_24_250": "fdm",
    "voron_24_300": "fdm",
    "voron_24_350": "fdm",
    "creality_k1c": "fdm",
    "creality_k2_plus": "fdm",
    "elegoo_mars_5_ultra": "msla",
    "elegoo_saturn_4_ultra": "msla",
    "formlabs_form_4": "msla",
    "formlabs_fuse_1p": "sls",
}

EXPECTED_MATERIALS: tuple[str, ...] = (
    "PLA",
    "PETG",
    "ABS",
    "ASA",
    "TPU",
    "PA_CF",
    "RESIN_STD",
    "RESIN_TOUGH",
    "SLS_PA12",
)

EXPECTED_HEAT_INSERTS: tuple[str, ...] = (
    "M2",
    "M2.5",
    "M3_voron",
    "M3_std",
    "M4",
    "M5",
)

_SCULTA_PRINT_BUILT: pathlib.Path | None = None


class SkipNotBuilt(Exception):
    """Raised when an optional artifact (sculta-print or research/) is not built yet."""


@dataclasses.dataclass(frozen=True)
class TestCase:
    id: str
    tier: int
    feature_id: str
    title: str
    requires: tuple[str, ...]
    fn: Callable[[], None]


def test_case(
    *,
    id: str,
    tier: int,
    feature_id: str,
    title: str,
    requires: tuple[str, ...],
) -> Callable[[Callable[[], None]], Callable[[], None]]:
    """Decorator attaching structured requirement metadata to a test function."""

    def decorator(fn: Callable[[], None]) -> Callable[[], None]:
        fn._e2e_meta = TestCase(  # type: ignore[attr-defined]
            id=id,
            tier=tier,
            feature_id=feature_id,
            title=title,
            requires=requires,
            fn=fn,
        )
        return fn

    return decorator


def collect_tests_from_module(mod: Any) -> list[TestCase]:
    cases: list[TestCase] = []
    for attr in dir(mod):
        obj = getattr(mod, attr)
        meta = getattr(obj, "_e2e_meta", None)
        if isinstance(meta, TestCase):
            cases.append(meta)
    cases.sort(key=lambda c: (c.tier, c.id))
    return cases


def cargo_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    if os.uname().sysname == "Darwin" and "DEVELOPER_DIR" not in env:
        clt = "/Library/Developer/CommandLineTools"
        if pathlib.Path(clt).exists():
            env["DEVELOPER_DIR"] = clt
    if extra:
        env.update(extra)
    return env


def run_cmd(
    args: list[str],
    *,
    cwd: pathlib.Path = REPO_ROOT,
    stdin_text: str | None = None,
    timeout: float = 60.0,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(a) for a in args],
        cwd=str(cwd),
        input=stdin_text,
        text=True,
        capture_output=True,
        timeout=timeout,
        env=cargo_env(env),
    )


def find_sculta_bin() -> pathlib.Path:
    for candidate in (
        os.environ.get("SCULTA_BIN"),
        str(REPO_ROOT / "target" / "release" / "sculta"),
        str(REPO_ROOT / "target" / "debug" / "sculta"),
    ):
        if candidate and pathlib.Path(candidate).is_file():
            return pathlib.Path(candidate)
    raise FileNotFoundError("Core binary target/release/sculta not found")


def find_sculta_mcp_bin() -> pathlib.Path:
    for candidate in (
        os.environ.get("SCULTA_MCP_BIN"),
        str(REPO_ROOT / "target" / "release" / "sculta-mcp"),
        str(REPO_ROOT / "target" / "debug" / "sculta-mcp"),
    ):
        if candidate and pathlib.Path(candidate).is_file():
            return pathlib.Path(candidate)
    raise FileNotFoundError("Core binary target/release/sculta-mcp not found")


def find_sculta_print_bin() -> pathlib.Path:
    global _SCULTA_PRINT_BUILT
    override = os.environ.get("SCULTA_PRINT_BIN")
    if override:
        p = pathlib.Path(override)
        if p.is_file():
            return p
        raise SkipNotBuilt(f"SCULTA_PRINT_BIN points to missing file: {p}")

    if _SCULTA_PRINT_BUILT is not None and _SCULTA_PRINT_BUILT.is_file():
        return _SCULTA_PRINT_BUILT

    release_bin = REPO_ROOT / "target" / "release" / "sculta-print"
    if release_bin.is_file():
        _SCULTA_PRINT_BUILT = release_bin
        return release_bin

    crate_toml = CRATES_DIR / "sculta-print" / "Cargo.toml"
    if crate_toml.is_file():
        # A cold release build can exceed the 300s budget. run_cmd lets
        # subprocess.TimeoutExpired escape, which the runner reports as a hard
        # test failure rather than the "not built yet" condition it actually is.
        try:
            proc = run_cmd(
                [
                    "cargo",
                    "build",
                    "--manifest-path",
                    str(REPO_ROOT / "Cargo.toml"),
                    "--release",
                    "-p",
                    "sculta-print",
                ],
                timeout=300.0,
            )
        except subprocess.TimeoutExpired as exc:
            raise SkipNotBuilt(
                "cargo build --release -p sculta-print exceeded the 300s build budget "
                f"(still running at timeout; partial output: {exc.output!r}). "
                "Build it once outside the suite or raise the budget."
            ) from exc
        if proc.returncode != 0:
            raise AssertionError(
                f"Failed to build crates/sculta-print:\n{proc.stdout}\n{proc.stderr}"
            )
        if release_bin.is_file():
            _SCULTA_PRINT_BUILT = release_bin
            return release_bin

    debug_bin = REPO_ROOT / "target" / "debug" / "sculta-print"
    if debug_bin.is_file():
        _SCULTA_PRINT_BUILT = debug_bin
        return debug_bin

    raise SkipNotBuilt("sculta-print crate/binary not yet created or built")


def require_sculta_print() -> pathlib.Path:
    return find_sculta_print_bin()


def require_research_file(rel_path: str) -> pathlib.Path:
    p = RESEARCH_DIR / rel_path
    if not p.exists():
        raise SkipNotBuilt(f"research artifact not yet created: research/{rel_path}")
    return p


def check_requirements_available(requires: tuple[str, ...]) -> tuple[bool, str]:
    for req in requires:
        if req == "core_baseline":
            continue
        if req == "sculta_print":
            try:
                find_sculta_print_bin()
            except SkipNotBuilt as exc:
                return False, str(exc)
        elif req == "research":
            if not RESEARCH_DIR.is_dir():
                return False, "research/ directory does not exist yet"
            marker_files = (
                "corpus/software.jsonl",
                "corpus/manufacturers.jsonl",
                "corpus/papers.jsonl",
            )
            missing = [m for m in marker_files if not (RESEARCH_DIR / m).is_file()]
            if len(missing) == len(marker_files):
                return False, "research/ corpus artifacts not yet created"
        else:
            return False, f"unknown requirement: {req}"
    return True, ""


def run_sculta(
    args: list[str],
    *,
    stdin_text: str | None = None,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    return run_cmd([str(find_sculta_bin()), *args], stdin_text=stdin_text, timeout=timeout)


def run_sculta_print(
    args: list[str],
    *,
    stdin_text: str | None = None,
    timeout: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    bin_path = require_sculta_print()
    return run_cmd([str(bin_path), *args], stdin_text=stdin_text, timeout=timeout)


def run_sculta_print_json(
    args: list[str],
    *,
    stdin_text: str | None = None,
    timeout: float = 60.0,
    allow_nonzero: bool = False,
) -> tuple[subprocess.CompletedProcess[str], Any]:
    full_args = list(args)
    if "--json" not in full_args:
        full_args.append("--json")
    proc = run_sculta_print(full_args, stdin_text=stdin_text, timeout=timeout)
    if not allow_nonzero and proc.returncode != 0:
        raise AssertionError(
            f"sculta-print {' '.join(full_args)} exited {proc.returncode}:\n"
            f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
    raw = proc.stdout.strip()
    if not raw:
        raise AssertionError(
            f"Expected JSON stdout from sculta-print {' '.join(full_args)}, got empty.\n"
            f"rc={proc.returncode} stderr={proc.stderr}"
        )
    parsed = _parse_trailing_json(raw)
    if parsed is _JSON_NOT_FOUND:
        raise AssertionError(
            f"Invalid JSON from sculta-print {' '.join(full_args)}: no JSON value found.\n"
            f"RAW:\n{raw}"
        )
    return proc, parsed


_JSON_NOT_FOUND = object()


def _parse_trailing_json(raw: str) -> Any:
    """Parse the JSON payload out of stdout that may carry extra log lines.

    `json.loads(raw)` on the whole of stdout means a single progress line, warning
    or debug print from the CLI breaks all 11 call sites of run_sculta_print_json
    with a JSONDecodeError, even though the payload itself is intact. Instead scan
    for the first position that starts a JSON value and decode from there.
    """
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    for start in range(len(raw)):
        if raw[start] not in "{[":
            continue
        try:
            return json.loads(raw[start:])
        except json.JSONDecodeError:
            continue
    return _JSON_NOT_FOUND


def verify_sculta_fixture(path: pathlib.Path, *, expect_ok: bool = True) -> dict[str, Any]:
    proc = run_sculta(["eval", "--strict", "--json"], stdin_text=path.read_text(encoding="utf-8"))
    if expect_ok:
        if proc.returncode != 0:
            raise AssertionError(
                f"Valid fixture {path.name} failed sculta eval --strict (rc={proc.returncode}): "
                f"{proc.stdout} {proc.stderr}"
            )
        data = json.loads(proc.stdout)
        if not data.get("ok"):
            raise AssertionError(f"Fixture {path.name} returned ok=false: {data}")
        parts = data.get("parts", {})
        if not isinstance(parts, dict) or not parts:
            raise AssertionError(f"Fixture {path.name} produced no parts: {data}")
        for pname, pinfo in parts.items():
            if not pinfo.get("watertight"):
                raise AssertionError(f"Fixture {path.name} part {pname} not watertight: {pinfo}")
            if pinfo.get("non_manifold_edges", -1) != 0:
                raise AssertionError(
                    f"Fixture {path.name} part {pname} has non-manifold edges: {pinfo}"
                )
        return data
    else:
        if proc.returncode == 0:
            raise AssertionError(f"Invalid fixture {path.name} unexpectedly passed sculta eval!")
        return {"ok": False, "returncode": proc.returncode, "output": proc.stdout or proc.stderr}


_O200K_ENCODING: Any = None


def _o200k_encoding() -> Any:
    """Return a cached o200k_base encoding.

    tiktoken.get_encoding re-reads and re-validates the BPE ranks on every call,
    and count_o200k_tokens is called once per budget assertion.
    """
    global _O200K_ENCODING
    if _O200K_ENCODING is None:
        import tiktoken  # type: ignore[import-not-found]

        _O200K_ENCODING = tiktoken.get_encoding("o200k_base")
    return _O200K_ENCODING


def count_o200k_tokens(obj_or_text: Any) -> int:
    try:
        enc = _o200k_encoding()
    except ImportError as exc:
        raise RuntimeError(
            "tiktoken is required for exact o200k_base token assertions"
        ) from exc
    text = (
        obj_or_text
        if isinstance(obj_or_text, str)
        # ensure_ascii=True (the default) escapes every non-ASCII character to
        # \uXXXX, so the measurement described a payload no client ever sends and
        # overstated the real cost of non-ASCII content by a wide margin.
        else json.dumps(obj_or_text, separators=(",", ":"), ensure_ascii=False)
    )
    return len(enc.encode(text))


class McpClient:
    """Line-delimited JSON-RPC 2.0 stdio client for sculta-mcp and sculta-print --mcp."""

    def __init__(self, cmd: list[str], *, cwd: pathlib.Path = REPO_ROOT, timeout: float = 15.0):
        self.cmd = [str(c) for c in cmd]
        self.cwd = cwd
        self.timeout = timeout
        self.proc: subprocess.Popen[str] | None = None
        self._next_id = 1
        # Own receive buffer. Reading through the BufferedReader while gating on
        # select() mixes two buffering layers and breaks the timeout (see _read_line).
        self._rx_buf = ""
        # Server-initiated messages (notifications, log records) carry no id. They
        # must be queued, never handed back as if they were a response.
        self._notifications: list[dict[str, Any]] = []

    def __enter__(self) -> "McpClient":
        self.proc = subprocess.Popen(
            self.cmd,
            cwd=str(self.cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=cargo_env(),
        )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3.0)

    def _read_line(self, timeout: float | None = None) -> str | None:
        """Read one newline-delimited line, honouring the timeout for real.

        The previous implementation called select() on the fd and then
        self.proc.stdout.readline(). Two things were wrong:

        * readline() on a BufferedReader blocks until it has a whole line, so a
          server that flushed half a line made select() report "ready" and then
          block forever -- the timeout did not apply. Measured: a 2.0s timeout
          against a server that stalls mid-line took 6.3s and could hang the
          entire e2e run.
        * bytes already pulled into the BufferedReader are invisible to select(),
          so a response could sit buffered while select() waited on an idle fd.

        Owning the buffer and reading with os.read() makes select() the only gate
        and lets a partial line time out correctly.
        """
        assert self.proc and self.proc.stdout
        wait = self.timeout if timeout is None else timeout
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + wait
        while True:
            nl = self._rx_buf.find("\n")
            if nl != -1:
                line = self._rx_buf[:nl]
                self._rx_buf = self._rx_buf[nl + 1 :]
                return line.rstrip("\r")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                return None
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                return None
            if not chunk:
                # EOF: hand back a trailing partial line rather than dropping it.
                if self._rx_buf:
                    line, self._rx_buf = self._rx_buf, ""
                    return line.rstrip("\r")
                return None
            self._rx_buf += chunk.decode("utf-8", errors="replace")

    def _write_line(self, raw_line: str) -> None:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write(raw_line + "\n")
        self.proc.stdin.flush()

    def send_raw(self, raw_line: str, *, expect_response: bool = True, wait: float | None = None) -> Any:
        self._write_line(raw_line)
        if not expect_response:
            line = self._read_line(timeout=wait if wait is not None else 0.25)
            return line
        line = self._read_line(timeout=wait)
        if line is None:
            stderr_rem = ""
            if self.proc.poll() is not None and self.proc.stderr:
                stderr_rem = self.proc.stderr.read()
            raise TimeoutError(
                f"Timed out waiting for JSON-RPC response from {self.cmd}. stderr={stderr_rem}"
            )
        return json.loads(line)

    def notifications(self) -> list[dict[str, Any]]:
        """Server-initiated messages seen while waiting for responses."""
        return list(self._notifications)

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        self._write_line(json.dumps(payload, separators=(",", ":")))

        # A server may push notifications (log records, progress, list_changed) at
        # any time. They have no id, so reading a single line and treating it as
        # the response raised "Mismatched JSON-RPC id" and then left every later
        # call permanently off by one. Skip id-less messages and keep waiting.
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stderr_rem = ""
                if self.proc.poll() is not None and self.proc.stderr:
                    stderr_rem = self.proc.stderr.read()
                raise TimeoutError(
                    f"Timed out waiting for JSON-RPC response to {method!r} (id={req_id}) "
                    f"from {self.cmd}. stderr={stderr_rem}"
                )
            line = self._read_line(timeout=remaining)
            if line is None:
                stderr_rem = ""
                if self.proc.poll() is not None and self.proc.stderr:
                    stderr_rem = self.proc.stderr.read()
                raise TimeoutError(
                    f"Timed out waiting for JSON-RPC response to {method!r} (id={req_id}) "
                    f"from {self.cmd}. stderr={stderr_rem}"
                )
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                self._notifications.append({"__unparsable__": line})
                continue
            if not isinstance(msg, dict):
                self._notifications.append({"__non_object__": msg})
                continue
            if msg.get("id") is None:
                self._notifications.append(msg)
                continue
            if msg.get("id") != req_id:
                raise AssertionError(f"Mismatched JSON-RPC id: expected {req_id}, got {msg}")
            return msg

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """Send a notification (no id, no response expected).

        Nothing is read here: any server-initiated message is picked up and queued
        by the next request() instead of being consumed as a phantom response.
        """
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._write_line(json.dumps(payload, separators=(",", ":")))

    def initialize(self) -> dict[str, Any]:
        resp = self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "sculta-print-e2e", "version": "1.0.0"},
            },
        )
        if "error" in resp:
            raise AssertionError(f"MCP initialize failed: {resp}")
        self.notify("notifications/initialized")
        return resp["result"]

    def ping(self) -> dict[str, Any]:
        resp = self.request("ping")
        if "error" in resp:
            raise AssertionError(f"MCP ping failed: {resp}")
        return resp["result"]

    def tools_list(self) -> list[dict[str, Any]]:
        resp = self.request("tools/list")
        if "error" in resp:
            raise AssertionError(f"MCP tools/list failed: {resp}")
        tools = resp.get("result", {}).get("tools")
        if not isinstance(tools, list):
            raise AssertionError(f"tools/list missing tools array: {resp}")
        return tools

    def tools_call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        if "error" in resp:
            raise AssertionError(f"MCP tools/call {name} returned protocol error: {resp}")
        return resp["result"]


def build_mcp_tool_args(
    tools: list[dict[str, Any]],
    tool_name: str,
    *,
    input_path: str | None = None,
    out_path: str | None = None,
    printer: str | None = None,
    material: str | None = None,
    orient: bool | None = None,
    tech: str | None = None,
    unit: str | None = None,
) -> dict[str, Any]:
    """Build tools/call arguments matching the tool's declared inputSchema.properties."""
    tool_def = next((t for t in tools if isinstance(t, dict) and t.get("name") == tool_name), None)
    props: dict[str, Any] = {}
    if isinstance(tool_def, dict):
        schema = tool_def.get("inputSchema") or {}
        if isinstance(schema, dict) and isinstance(schema.get("properties"), dict):
            props = schema["properties"]

    args: dict[str, Any] = {}

    def _pick(candidates: tuple[str, ...], value: Any, default_key: str, *, required_if_missing: bool = False) -> None:
        if value is None:
            return
        if props:
            for cand in candidates:
                if cand in props:
                    args[cand] = value
                    return
            if required_if_missing:
                args[default_key] = value
                return
            # A caller passed a value the tool schema does not expose. Dropping it
            # silently means the test then calls the tool *without* the printer /
            # material / orientation it was written to exercise, so the assertion
            # passes against a weaker call than intended and the coverage claim is
            # false. Fail loudly instead.
            raise AssertionError(
                f"build_mcp_tool_args: tool {tool_name!r} has no property among "
                f"{candidates} and no fallback; cannot pass {default_key}={value!r}. "
                f"Declared properties: {sorted(props)}"
            )
        else:
            args[default_key] = value

    _pick(
        ("input", "path", "file", "file_path", "input_path", "model", "source", "script"),
        input_path,
        "input",
        required_if_missing=True,
    )
    _pick(
        ("out", "output", "output_path", "out_path", "dest", "destination", "target"),
        out_path,
        "out",
        required_if_missing=True,
    )
    _pick(("printer", "printer_id", "profile"), printer, "printer")
    _pick(("material", "material_id", "filament"), material, "material")
    _pick(("orient", "auto_orient"), orient, "orient")
    _pick(("tech", "technology"), tech, "tech")
    _pick(("unit", "units"), unit, "unit")
    return args


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def inspect_png_bytes(data: bytes) -> dict[str, Any]:
    sig = b"\x89PNG\r\n\x1a\n"
    if not data.startswith(sig):
        raise AssertionError(f"Invalid PNG signature: {data[:16]!r}")
    pos = 8
    chunks: list[tuple[str, bytes]] = []
    ihdr: dict[str, int] | None = None
    idat_parts: list[bytes] = []
    palette: list[tuple[int, int, int]] = []
    saw_iend = False

    while pos < len(data):
        if pos + 8 > len(data):
            raise AssertionError("Truncated PNG chunk header")
        length, ctype_b = struct.unpack(">I4s", data[pos : pos + 8])
        pos += 8
        if pos + length + 4 > len(data):
            raise AssertionError(f"Truncated PNG chunk {ctype_b!r}")
        payload = data[pos : pos + length]
        crc_actual = struct.unpack(">I", data[pos + length : pos + length + 4])[0]
        crc_expected = zlib.crc32(ctype_b + payload) & 0xFFFFFFFF
        if crc_actual != crc_expected:
            raise AssertionError(
                f"PNG CRC mismatch in chunk {ctype_b!r}: {crc_actual:#x} != {crc_expected:#x}"
            )
        pos += length + 4
        ctype = ctype_b.decode("ascii", errors="replace")
        chunks.append((ctype, payload))
        if ctype == "IHDR":
            if length != 13:
                raise AssertionError(f"Invalid IHDR length: {length}")
            w, h, bd, ct, comp, filt, interlace = struct.unpack(">IIBBBBB", payload)
            ihdr = {
                "width": w,
                "height": h,
                "bit_depth": bd,
                "color_type": ct,
                "compression": comp,
                "filter": filt,
                "interlace": interlace,
            }
        elif ctype == "IDAT":
            idat_parts.append(payload)
        elif ctype == "PLTE":
            if length % 3 != 0:
                raise AssertionError(f"Invalid PLTE length: {length}")
            palette = [
                (payload[i], payload[i + 1], payload[i + 2]) for i in range(0, length, 3)
            ]
        elif ctype == "IEND":
            saw_iend = True
            break

    if ihdr is None:
        raise AssertionError("PNG missing IHDR")
    if not idat_parts:
        raise AssertionError("PNG missing IDAT")
    if not saw_iend:
        raise AssertionError("PNG missing IEND")

    raw = zlib.decompress(b"".join(idat_parts))
    distinct_colors: set[tuple[int, ...]] = set()
    w = ihdr["width"]
    h = ihdr["height"]
    bd = ihdr["bit_depth"]
    ct = ihdr["color_type"]
    bpp_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if w <= 0 or h <= 0:
        raise AssertionError(f"Invalid PNG dimensions: {w}x{h}")
    if ihdr["compression"] != 0 or ihdr["filter"] != 0:
        raise AssertionError(
            f"Unsupported PNG compression/filter header: {ihdr['compression']}/{ihdr['filter']}"
        )
    if bd != 8 or ct not in bpp_map or ihdr["interlace"] != 0:
        raise AssertionError(
            f"PNG pixel decoding requires 8-bit non-interlaced image, got "
            f"bit_depth={bd}, color_type={ct}, interlace={ihdr['interlace']}"
        )

    bpp = bpp_map[ct]
    stride = w * bpp
    expected_len = h * (1 + stride)
    if len(raw) != expected_len:
        raise AssertionError(
            f"PNG decompressed pixel length {len(raw)} != expected {expected_len} "
            f"for {w}x{h} ct={ct}"
        )

    prev = bytearray(stride)
    idx = 0
    step_y = max(1, h // 64)
    step_x = max(1, w // 64)
    for y in range(h):
        ftype = raw[idx]
        if ftype not in (0, 1, 2, 3, 4):
            raise AssertionError(f"Invalid PNG scanline filter type {ftype} at row {y}")
        idx += 1
        scan = bytearray(raw[idx : idx + stride])
        idx += stride
        if ftype == 1:
            for i in range(bpp, stride):
                scan[i] = (scan[i] + scan[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                scan[i] = (scan[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                up = prev[i]
                ul = prev[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + _paeth_predictor(left, up, ul)) & 0xFF
        if y % step_y == 0 and len(distinct_colors) < 256:
            for x in range(0, w, step_x):
                px = tuple(scan[x * bpp : x * bpp + min(3, bpp)])
                if ct == 3:
                    # Indexed colour: the scanline byte is a PLTE index, not a
                    # colour. Counting indices reports "distinct colours" that are
                    # wrong in both directions -- two indices may share one RGB,
                    # and an out-of-range index is not a colour at all.
                    if bd == 8:
                        index = px[0] if px else 0
                    else:
                        per_byte = 8 // bd
                        byte = scan[x // per_byte]
                        shift = 8 - bd * (x % per_byte + 1)
                        index = (byte >> shift) & ((1 << bd) - 1)
                    if index < len(palette):
                        px = palette[index]
                    else:
                        raise AssertionError(
                            f"PNG pixel references palette index {index} but PLTE has "
                            f"{len(palette)} entries"
                        )
                distinct_colors.add(px)
                if len(distinct_colors) >= 256:
                    break
        prev = scan

    return {
        "width": w,
        "height": h,
        "bit_depth": bd,
        "color_type": ct,
        "chunk_types": [c[0] for c in chunks],
        "idat_bytes": sum(len(p) for p in idat_parts),
        "distinct_colors_sampled": len(distinct_colors),
    }


def inspect_png(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        raise AssertionError(f"Missing PNG file: {path}")
    return inspect_png_bytes(path.read_bytes())


_IDENTITY_3MF_MAT: tuple[float, ...] = (
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 0.0, 1.0,
    0.0, 0.0, 0.0,
)


def _parse_3mf_transform(attr: str | None) -> tuple[float, ...]:
    if not attr or not attr.strip():
        return _IDENTITY_3MF_MAT
    parts = attr.strip().split()
    if len(parts) != 12:
        raise AssertionError(f"Invalid 3MF transform matrix (expected 12 floats): {attr!r}")
    return tuple(float(x) for x in parts)


def _compose_3mf_mat(local_m: tuple[float, ...], parent_m: tuple[float, ...]) -> tuple[float, ...]:
    """Compose two 4x3 row-vector 3MF affine matrices: p' = (p * local_m) * parent_m."""
    a = (
        (local_m[0], local_m[1], local_m[2], 0.0),
        (local_m[3], local_m[4], local_m[5], 0.0),
        (local_m[6], local_m[7], local_m[8], 0.0),
        (local_m[9], local_m[10], local_m[11], 1.0),
    )
    b = (
        (parent_m[0], parent_m[1], parent_m[2], 0.0),
        (parent_m[3], parent_m[4], parent_m[5], 0.0),
        (parent_m[6], parent_m[7], parent_m[8], 0.0),
        (parent_m[9], parent_m[10], parent_m[11], 1.0),
    )
    out: list[float] = []
    for r in range(4):
        for c in range(3):
            out.append(sum(a[r][k] * b[k][c] for k in range(4)))
    return tuple(out)


def _apply_3mf_mat(m: tuple[float, ...], pt: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = pt
    return (
        x * m[0] + y * m[3] + z * m[6] + m[9],
        x * m[1] + y * m[4] + z * m[7] + m[10],
        x * m[2] + y * m[5] + z * m[8] + m[11],
    )


def inspect_3mf(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"Missing or empty .3mf archive: {path}")

    with zipfile.ZipFile(path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise AssertionError(f"Corrupt ZIP entry in {path}: {bad}")
        infos = {info.filename: info for info in zf.infolist()}
        required = [
            "[Content_Types].xml",
            "_rels/.rels",
            "3D/3dmodel.model",
            "Metadata/model_settings.config",
            "Metadata/project_settings.config",
            "Metadata/plate_1.json",
            "Metadata/Slic3r_PE_model.config",
            "Metadata/plate_1.png",
        ]
        missing = [r for r in required if r not in infos]
        if missing:
            raise AssertionError(f".3mf {path} missing required entries: {missing}")

        non_deflate = [
            name
            for name, info in infos.items()
            if not info.is_dir() and info.compress_type != zipfile.ZIP_DEFLATED
        ]
        if non_deflate:
            raise AssertionError(
                f".3mf entries not RFC-1951 Deflate compressed (type=8): {non_deflate}"
            )

        content_types_xml = zf.read("[Content_Types].xml").decode("utf-8")
        ET.fromstring(content_types_xml)

        rels_xml = zf.read("_rels/.rels").decode("utf-8")
        rels_root = ET.fromstring(rels_xml)
        rel_targets = [
            el.attrib.get("Target", "")
            for el in rels_root.iter()
            if el.tag.endswith("Relationship")
        ]
        if not any("3dmodel.model" in t for t in rel_targets):
            raise AssertionError(f"_rels/.rels missing 3dmodel.model target: {rel_targets}")
        if not any("plate_1.png" in t for t in rel_targets):
            raise AssertionError(f"_rels/.rels missing plate_1.png target: {rel_targets}")

        model_xml_text = zf.read("3D/3dmodel.model").decode("utf-8")
        model_root = ET.fromstring(model_xml_text)
        unit = model_root.attrib.get("unit")
        if unit != "millimeter":
            raise AssertionError(f"Expected 3D/3dmodel.model unit='millimeter', got {unit!r}")

        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        objects_count = 0
        triangles_count = 0
        basematerials_count = 0
        colorgroups_count = 0
        build_items_count = 0
        objects_by_id: dict[str, dict[str, Any]] = {}
        build_items: list[tuple[str | None, tuple[float, ...]]] = []

        for el in model_root.iter():
            tag_local = el.tag.split("}")[-1]
            if tag_local == "vertex":
                xs.append(float(el.attrib["x"]))
                ys.append(float(el.attrib["y"]))
                zs.append(float(el.attrib["z"]))
            elif tag_local == "triangle":
                triangles_count += 1
            elif tag_local == "object":
                objects_count += 1
                oid = el.attrib.get("id")
                obj_verts: list[tuple[float, float, float]] = []
                obj_comps: list[tuple[str, tuple[float, ...]]] = []
                for sub in el.iter():
                    sub_tag = sub.tag.split("}")[-1]
                    if sub_tag == "vertex":
                        obj_verts.append((float(sub.attrib["x"]), float(sub.attrib["y"]), float(sub.attrib["z"])))
                    elif sub_tag == "component":
                        c_oid = sub.attrib.get("objectid")
                        if c_oid:
                            obj_comps.append((c_oid, _parse_3mf_transform(sub.attrib.get("transform"))))
                if oid:
                    objects_by_id[oid] = {"vertices": obj_verts, "components": obj_comps}
            elif tag_local == "basematerials":
                basematerials_count += 1
            elif tag_local == "colorgroup":
                colorgroups_count += 1
            elif tag_local == "item":
                build_items_count += 1
                build_items.append((el.attrib.get("objectid"), _parse_3mf_transform(el.attrib.get("transform"))))

        if not xs or triangles_count == 0 or objects_count == 0 or build_items_count == 0:
            raise AssertionError(
                f"3D/3dmodel.model incomplete geometry: verts={len(xs)}, tris={triangles_count}, "
                f"objs={objects_count}, items={build_items_count}"
            )

        def _collect_transformed_pts(
            oid: str,
            mat: tuple[float, ...],
            seen: set[str],
            out_pts: list[tuple[float, float, float]],
        ) -> None:
            if oid in seen or oid not in objects_by_id:
                return
            seen.add(oid)
            obj_data = objects_by_id[oid]
            for pt in obj_data["vertices"]:
                out_pts.append(_apply_3mf_mat(mat, pt))
            for child_oid, comp_mat in obj_data["components"]:
                _collect_transformed_pts(
                    child_oid,
                    _compose_3mf_mat(comp_mat, mat),
                    seen,
                    out_pts,
                )
            seen.remove(oid)

        world_pts: list[tuple[float, float, float]] = []
        for item_oid, item_mat in build_items:
            # A build item pointing at a missing object is a broken archive, not a
            # detail to skip. Silently continuing meant a 3MF whose build referenced
            # nothing produced an empty world_pts, the bbox then fell back to the
            # *untransformed* vertices of every object in the file, and the size
            # assertion passed against geometry that is not what the slicer would
            # place. Fail on the dangling reference instead.
            if not item_oid:
                raise AssertionError("3MF build item is missing its objectid attribute")
            if item_oid not in objects_by_id:
                raise AssertionError(
                    f"3MF build item references objectid={item_oid!r}, which is not "
                    f"declared in the model. Declared object ids: {sorted(objects_by_id)}"
                )
            _collect_transformed_pts(item_oid, item_mat, set(), world_pts)

        if not world_pts:
            raise AssertionError(
                "3MF build items resolved to no geometry; refusing to fall back to "
                "untransformed object vertices for the bounding box"
            )
        wxs = [p[0] for p in world_pts]
        wys = [p[1] for p in world_pts]
        wzs = [p[2] for p in world_pts]

        bbox_min = [min(wxs), min(wys), min(wzs)]
        bbox_max = [max(wxs), max(wys), max(wzs)]
        size = [bbox_max[i] - bbox_min[i] for i in range(3)]

        model_settings_raw = zf.read("Metadata/model_settings.config").decode("utf-8")
        ET.fromstring(model_settings_raw)

        project_settings = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
        plate_1 = json.loads(zf.read("Metadata/plate_1.json").decode("utf-8"))

        slic3r_pe_raw = zf.read("Metadata/Slic3r_PE_model.config").decode("utf-8")
        ET.fromstring(slic3r_pe_raw)

        thumb = inspect_png_bytes(zf.read("Metadata/plate_1.png"))
        if thumb["width"] != 256 or thumb["height"] != 256:
            raise AssertionError(
                f"Expected Metadata/plate_1.png 256x256, got {thumb['width']}x{thumb['height']}"
            )
        if thumb["distinct_colors_sampled"] <= 1:
            raise AssertionError(
                f"Expected non-blank Metadata/plate_1.png (>1 distinct color), got {thumb['distinct_colors_sampled']}"
            )

        total_compressed = sum(i.compress_size for i in infos.values())
        total_uncompressed = sum(i.file_size for i in infos.values())

    return {
        "entries": sorted(infos.keys()),
        "unit": unit,
        "vertices": len(xs),
        "triangles": triangles_count,
        "objects": objects_count,
        "basematerials": basematerials_count,
        "colorgroups": colorgroups_count,
        "build_items": build_items_count,
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "size": size,
        "model_settings_xml": model_settings_raw,
        "project_settings": project_settings,
        "plate_1": plate_1,
        "slic3r_pe_xml": slic3r_pe_raw,
        "thumbnail": thumb,
        "total_compressed": total_compressed,
        "total_uncompressed": total_uncompressed,
    }


def inspect_step(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"Missing or empty .step file: {path}")
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text.startswith("ISO-10303-21;"):
        raise AssertionError("STEP file missing ISO-10303-21; header")
    if not text.endswith("END-ISO-10303-21;"):
        raise AssertionError("STEP file missing END-ISO-10303-21; footer")
    if "SI_UNIT(.MILLI.,.METRE.)" not in text:
        raise AssertionError(
            f"STEP file {path.name} missing SI_UNIT(.MILLI.,.METRE.) millimeter declaration. "
            "This helper assumes millimetre coordinates; a metre-unit file needs an "
            "explicit conversion, so it is rejected rather than silently measured."
        )
    if "SI_UNIT($,.METRE.)" in text:
        raise AssertionError(
            f"STEP file {path.name} declares SI_UNIT($,.METRE.) (metres) instead of "
            "millimetres; the size assertions below are written in mm."
        )
    if "CLOSED_SHELL" not in text or "MANIFOLD_SOLID_BREP" not in text:
        raise AssertionError("STEP file missing CLOSED_SHELL or MANIFOLD_SOLID_BREP")

    # Build id -> coordinates for every CARTESIAN_POINT, and collect the ids that
    # are actually referenced by VERTEX_POINT. A plain regex over all
    # CARTESIAN_POINTs also sweeps up AXIS2_PLACEMENT_3D origins and other
    # construction geometry, which can sit far outside the solid and inflate the
    # bounding box -- the size assertion then measures the wrong thing.
    point_re = re.compile(
        r"CARTESIAN_POINT\s*\([^,]*,\s*\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)\s*\)"
    )
    all_points: dict[str, tuple[float, float, float]] = {}
    for stmt in text.split(";"):
        id_match = re.match(r"\s*#(\d+)\s*=", stmt)
        if not id_match:
            continue
        m = point_re.search(stmt)
        if not m:
            continue
        all_points[id_match.group(1)] = (float(m.group(1)), float(m.group(2)), float(m.group(3)))

    if not all_points:
        raise AssertionError("STEP file contains no parseable CARTESIAN_POINT entries")

    vertex_ids = set(re.findall(r"VERTEX_POINT\s*\([^,]*,\s*#(\d+)\s*\)", text))
    used_points = [all_points[i] for i in vertex_ids if i in all_points]
    if not used_points:
        # No VERTEX_POINT references at all (e.g. a faceted brep that only uses
        # poly_loop points): fall back to every point, and say so in the result.
        used_points = list(all_points.values())
        bbox_source = "all_cartesian_points"
    else:
        bbox_source = "vertex_points_only"

    xs = [c[0] for c in used_points]
    ys = [c[1] for c in used_points]
    zs = [c[2] for c in used_points]
    bbox_min = [min(xs), min(ys), min(zs)]
    bbox_max = [max(xs), max(ys), max(zs)]
    size = [bbox_max[i] - bbox_min[i] for i in range(3)]
    return {
        "cartesian_points": len(all_points),
        "bbox_points_used": len(used_points),
        "bbox_source": bbox_source,
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "size": size,
        "has_automotive_design": "AUTOMOTIVE_DESIGN" in text,
    }


def write_binary_box_stl(
    path: pathlib.Path,
    size_xyz: tuple[float, float, float],
    *,
    center_xy: tuple[float, float] = (0.0, 0.0),
    z0: float = 0.0,
) -> pathlib.Path:
    sx, sy, sz = size_xyz
    cx, cy = center_xy
    xmin, xmax = cx - sx / 2.0, cx + sx / 2.0
    ymin, ymax = cy - sy / 2.0, cy + sy / 2.0
    zmin, zmax = z0, z0 + sz
    p000 = (xmin, ymin, zmin)
    p100 = (xmax, ymin, zmin)
    p110 = (xmax, ymax, zmin)
    p010 = (xmin, ymax, zmin)
    p001 = (xmin, ymin, zmax)
    p101 = (xmax, ymin, zmax)
    p111 = (xmax, ymax, zmax)
    p011 = (xmin, ymax, zmax)
    tris = [
        (p000, p010, p110),
        (p000, p110, p100),
        (p001, p101, p111),
        (p001, p111, p011),
        (p000, p100, p101),
        (p000, p101, p001),
        (p010, p011, p111),
        (p010, p111, p110),
        (p000, p001, p011),
        (p000, p011, p010),
        (p100, p110, p111),
        (p100, p111, p101),
    ]
    buf = bytearray(b"sculta-print e2e generated binary STL".ljust(80, b"\x00"))
    buf.extend(struct.pack("<I", len(tris)))
    for a, b, c in tris:
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        buf.extend(struct.pack("<12fH", nx / ln, ny / ln, nz / ln, *a, *b, *c, 0))
    path.write_bytes(bytes(buf))
    return path


def inspect_stl(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        raise AssertionError(f"Missing STL file: {path}")
    raw = path.read_bytes()
    if len(raw) == 0:
        raise ValueError("Empty STL file (0 bytes)")

    # Check ASCII STL first if starts with 'solid' and parses cleanly
    if raw[:5].lower() == b"solid":
        try:
            text = raw.decode("utf-8")
            verts: list[tuple[float, float, float]] = []
            for m in re.finditer(
                r"vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", text
            ):
                coords = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
                if not all(math.isfinite(v) for v in coords):
                    raise ValueError("Non-finite vertex in ASCII STL")
                verts.append(coords)
            if verts and len(verts) % 3 == 0 and "endsolid" in text.lower():
                xs = [v[0] for v in verts]
                ys = [v[1] for v in verts]
                zs = [v[2] for v in verts]
                return {
                    "format": "ascii",
                    "triangles": len(verts) // 3,
                    "bbox_min": [min(xs), min(ys), min(zs)],
                    "bbox_max": [max(xs), max(ys), max(zs)],
                    "size": [max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)],
                }
        except (UnicodeDecodeError, ValueError):
            # A binary STL whose 80-byte header happens to start with "solid" can
            # decode as UTF-8 and then yield garbage coordinates. float() on those
            # raises ValueError, which used to escape the whole call and report a
            # malformed file instead of falling through to the binary parser.
            pass

    if len(raw) < 84:
        raise ValueError(f"Truncated binary STL (<84 bytes): {len(raw)}")
    tri_count = struct.unpack("<I", raw[80:84])[0]
    expected_len = 84 + 50 * tri_count
    if len(raw) != expected_len or tri_count == 0:
        raise ValueError(
            f"Invalid/truncated binary STL: len={len(raw)}, expected={expected_len}, tris={tri_count}"
        )
    xs, ys, zs = [], [], []
    for i in range(tri_count):
        off = 84 + i * 50
        vals = struct.unpack("<12fH", raw[off : off + 50])
        if not all(math.isfinite(v) for v in vals[:12]):
            raise ValueError("Non-finite float in binary STL")
        for j in (3, 6, 9):
            xs.append(vals[j])
            ys.append(vals[j + 1])
            zs.append(vals[j + 2])
    return {
        "format": "binary",
        "triangles": tri_count,
        "bbox_min": [min(xs), min(ys), min(zs)],
        "bbox_max": [max(xs), max(ys), max(zs)],
        "size": [max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)],
    }


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"Invalid JSONL at {path}:{lineno}: {exc}") from exc
        if not isinstance(obj, dict):
            raise AssertionError(f"Expected JSON object at {path}:{lineno}, got {type(obj)}")
        records.append(obj)
    return records


def is_valid_http_url(url: str) -> bool:
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urllib.parse.urlparse(url.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc) and "." in parsed.netloc


def _json_equal(a: Any, b: Any) -> bool:
    """Type-aware JSON equality.

    Plain `==` makes True == 1 and False == 0, so `value not in schema["enum"]`
    accepted `True` for an enum of [1] and `0` for an enum of [False]. bool must
    only ever equal bool.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if type(a) is not type(b):
        return False
    return a == b


def _resolve_ref(ref: str, root: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve a local JSON pointer ref such as '#/$defs/Part'."""
    if not isinstance(ref, str) or not ref.startswith("#"):
        return None
    node: Any = root
    for raw_part in ref[1:].split("/"):
        if raw_part == "":
            continue
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return None
    return node if isinstance(node, dict) else None


def validate_json_schema_subset(
    value: Any,
    schema: dict[str, Any],
    path: str = "$",
    *,
    _root: dict[str, Any] | None = None,
) -> list[str]:
    """Pure-Python JSON Schema validator supporting common Draft-07/2020-12 keywords.

    Unsupported keywords used to be ignored, which reads as "valid": a schema that
    constrained something only through $ref, allOf, oneOf, not or const validated
    every value vacuously. Those are now implemented, and an unresolvable $ref is
    reported as an error instead of silently passing.
    """
    if not isinstance(schema, dict):
        return []

    root = schema if _root is None else _root
    errors: list[str] = []

    if "$ref" in schema:
        resolved = _resolve_ref(schema["$ref"], root)
        if resolved is None:
            return [f"{path}: unresolvable $ref {schema['$ref']!r}"]
        errors.extend(validate_json_schema_subset(value, resolved, path, _root=root))

    expected_type = schema.get("type")
    if expected_type is not None:
        types = expected_type if isinstance(expected_type, list) else [expected_type]
        type_ok = False
        for t in types:
            if t == "object" and isinstance(value, dict):
                type_ok = True
            elif t == "array" and isinstance(value, list):
                type_ok = True
            elif t == "string" and isinstance(value, str):
                type_ok = True
            elif t == "boolean" and isinstance(value, bool):
                type_ok = True
            elif t == "integer" and isinstance(value, int) and not isinstance(value, bool):
                type_ok = True
            elif t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                type_ok = True
            elif t == "null" and value is None:
                type_ok = True
        if not type_ok:
            errors.append(f"{path}: expected type {expected_type}, got {type(value).__name__}")
            return errors

    if "const" in schema and not _json_equal(value, schema["const"]):
        errors.append(f"{path}: value {value!r} != const {schema['const']!r}")

    if "enum" in schema and not any(_json_equal(value, opt) for opt in schema["enum"]):
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: string length {len(value)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: string length {len(value)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: string {value!r} does not match pattern {schema['pattern']!r}")
        if schema.get("format") == "uri" and not is_valid_http_url(value):
            errors.append(f"{path}: invalid URI {value!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: {value} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: {value} >= exclusiveMaximum {schema['exclusiveMaximum']}")
        if "multipleOf" in schema and schema["multipleOf"]:
            if math.fmod(value, schema["multipleOf"]) != 0:
                errors.append(f"{path}: {value} is not a multiple of {schema['multipleOf']}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: array len {len(value)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: array len {len(value)} > maxItems {schema['maxItems']}")
        if schema.get("uniqueItems"):
            for i in range(len(value)):
                for j in range(i + 1, len(value)):
                    if _json_equal(value[i], value[j]):
                        errors.append(f"{path}: duplicate items at {i} and {j} violate uniqueItems")
                        break
        if "items" in schema and isinstance(schema["items"], dict):
            for idx, item in enumerate(value):
                errors.extend(
                    validate_json_schema_subset(item, schema["items"], f"{path}[{idx}]", _root=root)
                )

    if isinstance(value, dict):
        if "minProperties" in schema and len(value) < schema["minProperties"]:
            errors.append(f"{path}: {len(value)} properties < minProperties {schema['minProperties']}")
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            errors.append(f"{path}: {len(value)} properties > maxProperties {schema['maxProperties']}")
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required key {req!r}")
        props = schema.get("properties", {})
        for k, subschema in props.items():
            if k in value and isinstance(subschema, dict):
                errors.extend(
                    validate_json_schema_subset(value[k], subschema, f"{path}.{k}", _root=root)
                )
        if schema.get("additionalProperties") is False:
            extra = set(value.keys()) - set(props.keys())
            if extra:
                errors.append(f"{path}: unexpected additionalProperties {sorted(extra)}")
        elif isinstance(schema.get("additionalProperties"), dict):
            for k in value.keys() - set(props.keys()):
                errors.extend(
                    validate_json_schema_subset(
                        value[k], schema["additionalProperties"], f"{path}.{k}", _root=root
                    )
                )

    # Combinators last, so their sub-errors are reported alongside the rest.
    for sub in schema.get("allOf", []) if isinstance(schema.get("allOf"), list) else []:
        if isinstance(sub, dict):
            errors.extend(validate_json_schema_subset(value, sub, path, _root=root))

    if isinstance(schema.get("anyOf"), list):
        if not any(
            not validate_json_schema_subset(value, sub, path, _root=root)
            for sub in schema["anyOf"]
            if isinstance(sub, dict)
        ):
            errors.append(f"{path}: value {value!r} matches none of anyOf {schema['anyOf']}")

    if isinstance(schema.get("oneOf"), list):
        matches = sum(
            1
            for sub in schema["oneOf"]
            if isinstance(sub, dict) and not validate_json_schema_subset(value, sub, path, _root=root)
        )
        if matches != 1:
            errors.append(
                f"{path}: value {value!r} matched {matches} oneOf branches, expected exactly 1"
            )

    if isinstance(schema.get("not"), dict):
        if not validate_json_schema_subset(value, schema["not"], path, _root=root):
            errors.append(f"{path}: value {value!r} matches forbidden 'not' schema")

    return errors


def extract_urls_from_record(rec: Any) -> list[str]:
    urls: list[str] = []
    if isinstance(rec, str):
        if rec.startswith(("http://", "https://")):
            urls.append(rec)
    elif isinstance(rec, list):
        for item in rec:
            urls.extend(extract_urls_from_record(item))
    elif isinstance(rec, dict):
        for v in rec.values():
            urls.extend(extract_urls_from_record(v))
    return urls


def extract_printers(profiles_json: Any) -> list[dict[str, Any]]:
    if isinstance(profiles_json, list):
        return [p for p in profiles_json if isinstance(p, dict)]
    if isinstance(profiles_json, dict):
        for key in ("printers", "printer_profiles"):
            val = profiles_json.get(key)
            if isinstance(val, list):
                return [p for p in val if isinstance(p, dict)]
            if isinstance(val, dict):
                out = []
                for k, v in val.items():
                    if isinstance(v, dict):
                        item = dict(v)
                        item.setdefault("id", k)
                        out.append(item)
                return out
    raise AssertionError(f"Could not find printers list in profiles JSON: {profiles_json}")


def extract_materials(profiles_json: Any) -> list[Any]:
    if isinstance(profiles_json, dict):
        for key in ("materials", "filaments", "material_profiles"):
            val = profiles_json.get(key)
            if isinstance(val, list):
                return val
            if isinstance(val, dict):
                return [{"id": k, **v} if isinstance(v, dict) else {"id": k} for k, v in val.items()]
    raise AssertionError(f"Could not find materials list in profiles JSON: {profiles_json}")


def printer_id_of(p: dict[str, Any]) -> str:
    for key in ("id", "profile_id", "name"):
        if key in p and isinstance(p[key], str):
            return p[key]
    raise AssertionError(f"Printer object missing id: {p}")


def printer_tech_of(p: dict[str, Any]) -> str:
    for key in ("tech", "technology", "process"):
        if key in p and isinstance(p[key], str):
            return p[key].lower()
    raise AssertionError(f"Printer object missing tech: {p}")


def printer_volume_of(p: dict[str, Any]) -> tuple[float, float, float]:
    for key in ("build_volume_mm", "build_volume", "volume_mm", "bed_mm"):
        val = p.get(key)
        if isinstance(val, (list, tuple)) and len(val) == 3:
            return (float(val[0]), float(val[1]), float(val[2]))
        if isinstance(val, dict):
            for xk, yk, zk in (("x", "y", "z"), ("x_mm", "y_mm", "z_mm"), ("width", "depth", "height")):
                if xk in val and yk in val and zk in val:
                    return (float(val[xk]), float(val[yk]), float(val[zk]))
    if all(k in p for k in ("x_mm", "y_mm", "z_mm")):
        return (float(p["x_mm"]), float(p["y_mm"]), float(p["z_mm"]))
    raise AssertionError(f"Printer object missing build volume: {p}")


def find_all_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            out.extend(find_all_strings(item))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.append(str(k))
            out.extend(find_all_strings(v))
    return out


_FAILING_STATUSES = {"fail", "failed", "warn", "warning", "error"}
_PASSING_STATUSES = {"pass", "passed", "ok", "clean"}
_FAILING_SEVERITIES = {"warn", "warning", "error", "fail", "critical", "fatal"}
_DEFECT_BOOL_RE = re.compile(
    r"(exceed|violation|overlap|collid|collision|suction|cavity|trap|unstable|tip|exclusion|cutter|non_manifold|failed|out_of_bounds)"
)
_POSITIVE_BOOL_KEYS = {
    "watertight",
    "manifold",
    "is_watertight",
    "is_manifold",
    "fits_volume",
    "fits_build_volume",
    "in_bounds",
    "bed_stable",
    "stable",
    "clearance_ok",
    "wall_thickness_ok",
    "overhang_ok",
    "islands_ok",
}
_DEFECT_COUNT_RE = re.compile(
    r"(floating_island|island_count|^islands$|collision|overlap|intersection|suction|cavity|trapped|thin_wall|thin_face|overhang_face|overhang_count|bridge_fail|non_manifold|violation|issue_count|error_count|warning_count|failure_count)"
)


def _is_dict_failing(d: dict[str, Any]) -> bool:
    if (
        d.get("passed") is False
        or d.get("ok") is False
        or d.get("pass") is False
        or d.get("clean") is False
        or d.get("failed") is True
        or d.get("flagged") is True
    ):
        return True
    if str(d.get("status", "")).lower() in _FAILING_STATUSES:
        return True
    if str(d.get("severity", "")).lower() in _FAILING_SEVERITIES:
        return True
    return False


def _is_dict_explicitly_passing(d: dict[str, Any]) -> bool:
    if d.get("passed") is True or d.get("ok") is True or d.get("pass") is True:
        return True
    return str(d.get("status", "")).lower() in _PASSING_STATUSES


def extract_issue_texts(report: Any) -> list[str]:
    """Extract diagnostic/warning/error issue descriptions from opaque check JSON."""
    texts: list[str] = []
    if not isinstance(report, dict):
        return texts

    for key in ("issues", "warnings", "errors", "failures", "violations"):
        val = report.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, dict) and _is_dict_explicitly_passing(item) and not _is_dict_failing(item):
                    continue
                texts.append(json.dumps(item).lower())

    for key in ("findings", "diagnostics"):
        val = report.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    if _is_dict_failing(item) or (
                        not _is_dict_explicitly_passing(item)
                        and str(item.get("severity", "")).lower() != "info"
                    ):
                        texts.append(json.dumps(item).lower())
                elif isinstance(item, str) and item.strip():
                    texts.append(item.lower())

    # Defect booleans and defect counters are harvested unconditionally. The old
    # `not parent_passing` gate meant a report that said {"ok": true, "passed": true}
    # while carrying {"collision": true} or {"non_manifold_edges": 4} produced an
    # empty issue list. That is exactly the contradiction a DFM check must surface:
    # assert_check_flags then failed ("no warning/failure") even though the defect
    # was right there, and assert_check_clean waved the same report through.
    for key, val in report.items():
        k_low = str(key).lower()
        if isinstance(val, dict):
            if _is_dict_failing(val):
                texts.append((k_low + " " + json.dumps(val)).lower())
            texts.extend(extract_issue_texts(val))
        elif isinstance(val, list) and key not in (
            "parts",
            "vertices",
            "triangles",
            "faces",
            "issues",
            "warnings",
            "errors",
            "failures",
            "violations",
            "findings",
            "diagnostics",
        ):
            for item in val:
                if isinstance(item, dict):
                    if _is_dict_failing(item):
                        texts.append(json.dumps(item).lower())
                    texts.extend(extract_issue_texts(item))
        elif (
            val is True
            and _DEFECT_BOOL_RE.search(k_low)
            and not k_low.startswith(("no_", "not_", "allow_", "ignore_", "supports_"))
        ):
            texts.append(f"{k_low}: true")
        elif val is False and k_low in _POSITIVE_BOOL_KEYS:
            texts.append(f"{k_low}: false")
        elif (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and val > 0
            and _DEFECT_COUNT_RE.search(k_low)
        ):
            texts.append(f"{k_low}: {val}")
    return texts


def report_has_failure_or_warning(report: Any) -> bool:
    if not isinstance(report, dict) or len(report) == 0:
        return False
    if report.get("passed") is False or report.get("ok") is False or report.get("printable") is False:
        return True
    if str(report.get("status", "")).lower() in _FAILING_STATUSES:
        return True
    return len(extract_issue_texts(report)) > 0


def assert_check_flags(report: Any, keywords: tuple[str, ...], context: str) -> None:
    if not report_has_failure_or_warning(report):
        flat = json.dumps(report).lower()
        raise AssertionError(
            f"Expected DFM check to flag issue ({context}, keywords={keywords}), "
            f"but report showed no warning/failure:\n{flat[:1200]}"
        )
    issue_texts = extract_issue_texts(report)
    issue_blob = "\n".join(issue_texts)
    if not issue_blob or not any(kw.lower() in issue_blob for kw in keywords):
        raise AssertionError(
            f"DFM check flagged an issue for {context}, but none of {keywords} matched "
            f"extracted issue texts:\n{issue_blob[:1200]}\n(full={json.dumps(report)[:600]})"
        )


def assert_check_clean(report: Any, context: str) -> None:
    if not isinstance(report, dict) or len(report) == 0:
        raise AssertionError(f"Expected non-empty dict report for {context}, got: {report!r}")
    if report.get("passed") is False or report.get("ok") is False or report.get("printable") is False:
        raise AssertionError(f"Expected clean pass for {context}, got: {report}")
    if str(report.get("status", "")).lower() in _FAILING_STATUSES:
        raise AssertionError(f"Expected clean status for {context}, got status={report.get('status')!r}: {report}")
    for key in ("errors", "failures", "violations"):
        val = report.get(key)
        if isinstance(val, list) and len(val) > 0:
            raise AssertionError(f"Expected no {key} for {context}, got: {val}")
    issue_texts = extract_issue_texts(report)
    if issue_texts:
        raise AssertionError(f"Expected no failed sub-checks/warnings/errors for {context}, got: {issue_texts[:10]}")


_TIMING_KEY_RE = re.compile(r"(time|latency|elapsed|duration|_ms$|_s$|_sec$|timestamp|date)")


def parse_structured_bench_output(stdout: str) -> dict[str, Any]:
    """Parse JSON or structured key-value/tabular metrics from bench_efficiency.py."""
    raw = stdout.strip()
    if not raw:
        raise AssertionError("bench_efficiency.py produced empty stdout")

    all_items: dict[str, Any] = {}
    fmt = "text"

    parsed_json: Any = None
    if raw.startswith("{") or raw.startswith("["):
        try:
            parsed_json = json.loads(raw)
        except json.JSONDecodeError:
            parsed_json = None

    if isinstance(parsed_json, (dict, list)):
        fmt = "json"

        def _flatten(obj: Any, prefix: str) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    nxt = f"{prefix}.{k}" if prefix else str(k)
                    _flatten(v, nxt)
            elif isinstance(obj, list):
                for idx, v in enumerate(obj):
                    _flatten(v, f"{prefix}[{idx}]")
            else:
                all_items[prefix] = obj

        _flatten(parsed_json, "")
    else:
        for line in raw.splitlines():
            s = line.strip()
            if not s or set(s) <= set("-|=+: "):
                continue
            if s.startswith("|") and "|" in s[1:]:
                cells = [c.strip() for c in s.strip("|").split("|")]
                if len(cells) >= 2 and cells[0] and not set(cells[0]) <= set("-: "):
                    key = re.sub(r"\s+", "_", cells[0].lower())
                    all_items[key] = " | ".join(cells[1:])
                continue
            m = re.match(r"^([A-Za-z0-9_ ./()-]{2,60}?)\s*[:=]\s*(.+)$", s)
            if m:
                key = re.sub(r"\s+", "_", m.group(1).strip().lower())
                all_items[key] = m.group(2).strip()

    if len(all_items) < 2:
        raise AssertionError(
            f"Expected structured JSON or >=2 metric lines from bench_efficiency.py, got:\n{raw[:800]}"
        )

    deterministic: dict[str, Any] = {
        k: v for k, v in all_items.items() if not _TIMING_KEY_RE.search(k.lower())
    }
    return {
        "format": fmt,
        "keys": sorted(all_items.keys()),
        "deterministic": deterministic,
        "all_items": all_items,
    }


def extract_numeric_field(obj: Any, candidate_keys: tuple[str, ...]) -> float | None:
    if isinstance(obj, dict):
        for k in candidate_keys:
            v = obj.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
    # Lists are traversed too. A report shaped {"parts": [{"size_mm": 20}, ...]}
    # used to return None, and every caller degrades None into a keyword check or
    # a skipped assertion -- so a shape change silently disarmed the test.
    if isinstance(obj, (list, tuple)):
        for item in obj:
            found = extract_numeric_field(item, candidate_keys)
            if found is not None:
                return found
        return None
    if isinstance(obj, dict):
        for v in obj.values():
            found = extract_numeric_field(v, candidate_keys)
            if found is not None:
                return found
    return None


def extract_bbox_size_mm(obj: Any) -> tuple[float, float, float] | None:
    if isinstance(obj, dict):
        for key in ("size_mm", "size", "extents_mm", "dimensions_mm"):
            v = obj.get(key)
            if isinstance(v, (list, tuple)) and len(v) == 3:
                return (float(v[0]), float(v[1]), float(v[2]))
            if isinstance(v, dict) and all(k in v for k in ("x", "y", "z")):
                return (float(v["x"]), float(v["y"]), float(v["z"]))
        bmin = obj.get("bbox_min") or obj.get("min_mm")
        bmax = obj.get("bbox_max") or obj.get("max_mm")
        if isinstance(bmin, (list, tuple)) and isinstance(bmax, (list, tuple)) and len(bmin) == 3 and len(bmax) == 3:
            return (float(bmax[0]) - float(bmin[0]), float(bmax[1]) - float(bmin[1]), float(bmax[2]) - float(bmin[2]))
    # Same list-traversal gap as extract_numeric_field: a bbox nested in an array
    # (e.g. {"parts": [{"bbox_min": ..., "bbox_max": ...}]}) returned None, which
    # made the 20/30/40 mm assertions in the MCP print_check test disappear.
    if isinstance(obj, (list, tuple)):
        for item in obj:
            found = extract_bbox_size_mm(item)
            if found is not None:
                return found
        return None
    if isinstance(obj, dict):
        for v in obj.values():
            found = extract_bbox_size_mm(v)
            if found is not None:
                return found
    return None


def temp_dir(prefix: str = "sculta_print_e2e_") -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix=prefix)
