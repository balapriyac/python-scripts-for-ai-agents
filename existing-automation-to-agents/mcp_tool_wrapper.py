#!/usr/bin/env python3
"""
mcp_tool_wrapper.py - Turn plain Python functions into an MCP server.

The Model Context Protocol (MCP) is how local LLM apps (Claude Desktop,
Cursor, VS Code, Ollama front-ends, ...) discover and call tools. This script
needs no SDK: it reads the type hints and docstrings of ordinary functions,
builds the tool definitions, and serves them over stdio, the transport that
local clients use when they launch your script as a subprocess.

MCP changed shape in 2026. This server speaks both eras on one connection:

  legacy  - the client sends `initialize`, then `notifications/initialized`,
            then ordinary requests (revisions 2024-11-05 ... 2025-11-25).
  modern  - revision 2026-07-28 has no handshake. Every request carries its
            protocol version in `_meta`, and `server/discover` reports what the
            server supports.

Modes:
  serve (default)   run the stdio server
  --list            print the tool definitions the server would advertise
  --call NAME       run one tool locally: --call add_numbers --args '{"a":1,"b":2}'
  --print-config    print a client config snippet that launches this script
  --demo            start a server in a subprocess and talk to it in both eras

Use your own functions:  python mcp_tool_wrapper.py --tools my_tools.py
(Importing that file runs its top-level code, so only use code you trust.)

Standard library only. Python 3.10+.
"""
from __future__ import annotations

import argparse
import datetime as dt
import enum
import importlib.util
import inspect
import json
import re
import subprocess
import sys
import traceback
import types
import typing
from pathlib import Path

SERVER_NAME = "python-function-tools"
SERVER_VERSION = "1.0.0"

MODERN_VERSION = "2026-07-28"
LEGACY_VERSIONS = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]

META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPS = "io.modelcontextprotocol/clientCapabilities"
META_SERVER = "io.modelcontextprotocol/serverInfo"

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = (
    -32700, -32600, -32601, -32602, -32603)
UNSUPPORTED_VERSION = -32022

MAX_RESULT_CHARS = 100_000


def log(*parts):
    """stdout is reserved for protocol messages, so all logging goes to stderr."""
    print(*parts, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Functions -> tool definitions
# --------------------------------------------------------------------------- #

def parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Return (description, {param: text}) from a Google-style docstring."""
    if not doc:
        return "", {}
    lines = inspect.cleandoc(doc).splitlines()
    description, params, current, in_args = [], {}, None, False
    for line in lines:
        stripped = line.strip()
        if re.match(r"^(Args|Arguments|Parameters):\s*$", stripped):
            in_args, current = True, None
            continue
        if re.match(r"^(Returns?|Raises?|Yields?|Examples?|Notes?):\s*$", stripped):
            in_args, current = False, None
            continue
        if in_args:
            m = re.match(r"^(\*{0,2}\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$", stripped)
            if m and (len(line) - len(line.lstrip())) <= 4:
                current = m.group(1).lstrip("*")
                params[current] = m.group(2).strip()
            elif current and stripped:
                params[current] += " " + stripped
        elif not params:
            description.append(stripped)
    text = " ".join(" ".join(description).split("  "))
    first_paragraph = re.split(r"\n\s*\n", "\n".join(description).strip())[0]
    return " ".join(first_paragraph.split()) or text.strip(), params


def type_to_schema(tp) -> dict:
    """Translate a Python type hint into a JSON Schema fragment."""
    if tp is inspect.Parameter.empty or tp is typing.Any:
        return {}
    origin, args = typing.get_origin(tp), typing.get_args(tp)

    if origin is typing.Union or origin is getattr(types, "UnionType", None):
        non_none = [a for a in args if a is not type(None)]
        parts = [type_to_schema(a) for a in non_none]
        if len(parts) == 1:
            return parts[0]
        return {"anyOf": parts}
    if origin is typing.Literal:
        values = list(args)
        kinds = {type(v) for v in values}
        schema: dict = {"enum": values}
        if kinds == {str}:
            schema["type"] = "string"
        elif kinds <= {int}:
            schema["type"] = "integer"
        return schema
    if origin in (list, set, frozenset, tuple):
        item = type_to_schema(args[0]) if args else {}
        schema = {"type": "array"}
        if item:
            schema["items"] = item
        return schema
    if origin is dict:
        return {"type": "object"}
    if inspect.isclass(tp):
        if issubclass(tp, enum.Enum):
            return {"type": "string", "enum": [m.value for m in tp]}
        if issubclass(tp, bool):
            return {"type": "boolean"}
        if issubclass(tp, int):
            return {"type": "integer"}
        if issubclass(tp, float):
            return {"type": "number"}
        if issubclass(tp, str):
            return {"type": "string"}
        if issubclass(tp, dt.datetime):
            return {"type": "string", "format": "date-time"}
        if issubclass(tp, dt.date):
            return {"type": "string", "format": "date"}
        if issubclass(tp, (list, set, frozenset, tuple)):
            return {"type": "array"}
        if issubclass(tp, dict):
            return {"type": "object"}
    return {}


def jsonable(value):
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in value]
    return repr(value)


class Tool:
    """One Python function exposed as an MCP tool."""

    def __init__(self, func, name: str | None = None):
        self.func = func
        self.name = name or func.__name__
        self.description, param_docs = parse_docstring(func.__doc__)
        sig = inspect.signature(func)
        try:
            hints = typing.get_type_hints(func)
        except Exception:
            hints = {}
        props, required = {}, []
        self.hints: dict[str, object] = {}
        for pname, p in sig.parameters.items():
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            hint = hints.get(pname, p.annotation)
            self.hints[pname] = hint
            schema = type_to_schema(hint)
            if pname in param_docs:
                schema["description"] = param_docs[pname]
            if p.default is inspect.Parameter.empty:
                required.append(pname)
            else:
                schema["default"] = jsonable(p.default)
            props[pname] = schema
        self.input_schema = {"type": "object", "properties": props}
        if required:
            self.input_schema["required"] = required
        self.input_schema["additionalProperties"] = False
        if not self.description:
            log(f"warning: tool '{self.name}' has no docstring; the model will have little to go on")

    def definition(self) -> dict:
        return {"name": self.name, "description": self.description,
                "inputSchema": self.input_schema}

    # -- argument checking: the model's arguments are untrusted input -------- #
    def check_and_convert(self, arguments: dict) -> dict:
        if not isinstance(arguments, dict):
            raise ToolInputError("arguments must be a JSON object")
        props = self.input_schema["properties"]
        unknown = sorted(set(arguments) - set(props))
        if unknown:
            raise ToolInputError(f"unknown argument(s): {', '.join(unknown)}; allowed: {', '.join(props) or 'none'}")
        missing = [r for r in self.input_schema.get("required", []) if r not in arguments]
        if missing:
            raise ToolInputError(f"missing required argument(s): {', '.join(missing)}")
        converted = {}
        for key, value in arguments.items():
            converted[key] = self._convert(key, value, props[key], self.hints.get(key))
        return converted

    def _convert(self, key, value, schema, hint):
        problem = validate_value(value, schema)
        if problem:
            raise ToolInputError(f"argument '{key}': {problem}")
        if inspect.isclass(hint):
            if issubclass(hint, enum.Enum):
                return hint(value)
            if issubclass(hint, dt.datetime):
                return dt.datetime.fromisoformat(value)
            if issubclass(hint, dt.date):
                try:
                    return dt.date.fromisoformat(value)
                except ValueError:
                    raise ToolInputError(f"argument '{key}': expected a date like 2026-03-31")
        return value

    def run(self, arguments: dict):
        return self.func(**self.check_and_convert(arguments))


class ToolInputError(Exception):
    pass


def validate_value(value, schema) -> str | None:
    """Small JSON Schema subset check; returns a problem description or None."""
    if "anyOf" in schema:
        if any(validate_value(value, s) is None for s in schema["anyOf"]):
            return None
        return "does not match any allowed type"
    if value is None:
        return None if schema.get("type") == "null" else "null is not allowed"
    kind = schema.get("type")
    if "enum" in schema and value not in schema["enum"]:
        return f"must be one of {schema['enum']}"
    if kind == "string" and not isinstance(value, str):
        return f"expected string, got {type(value).__name__}"
    if kind == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
        return f"expected integer, got {type(value).__name__}"
    if kind == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))):
        return f"expected number, got {type(value).__name__}"
    if kind == "boolean" and not isinstance(value, bool):
        return f"expected boolean, got {type(value).__name__}"
    if kind == "array":
        if not isinstance(value, list):
            return f"expected array, got {type(value).__name__}"
        for i, item in enumerate(value):
            problem = validate_value(item, schema.get("items", {}))
            if problem:
                return f"item {i}: {problem}"
    if kind == "object" and not isinstance(value, dict):
        return f"expected object, got {type(value).__name__}"
    return None


# --------------------------------------------------------------------------- #
# Built-in demo functions (plain Python, no MCP anywhere in sight)
# --------------------------------------------------------------------------- #

def add_numbers(a: float, b: float) -> float:
    """Add two numbers and return the sum.

    Args:
        a: First number.
        b: Second number.
    """
    return a + b


def convert_temperature(value: float, to: typing.Literal["celsius", "fahrenheit"]) -> str:
    """Convert a temperature between Celsius and Fahrenheit.

    Args:
        value: The temperature to convert, in the opposite unit of `to`.
        to: The unit to convert into.
    """
    if to == "fahrenheit":
        return f"{value} C = {value * 9 / 5 + 32:.1f} F"
    return f"{value} F = {(value - 32) * 5 / 9:.1f} C"


def days_between(start: dt.date, end: dt.date) -> int:
    """Count the days from one date to another (negative if end is earlier).

    Args:
        start: Start date, formatted YYYY-MM-DD.
        end: End date, formatted YYYY-MM-DD.
    """
    return (end - start).days


def slugify(text: str, separator: str = "-") -> str:
    """Turn a title into a lowercase, URL-friendly slug.

    Args:
        text: The text to convert.
        separator: Character placed between words.
    """
    words = re.findall(r"[a-z0-9]+", text.lower())
    return separator.join(words)


def word_stats(text: str, top: int = 3) -> dict:
    """Count words in a text and list the most frequent ones.

    Args:
        text: The text to analyse.
        top: How many frequent words to list.
    """
    words = re.findall(r"[a-z']+", text.lower())
    counts: dict[str, int] = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: max(top, 0)]
    return {"words": len(words), "unique": len(counts), "most_common": dict(ranked)}


def explode(message: str = "boom") -> str:
    """Always fails; shows how a tool error reaches the model.

    Args:
        message: Text of the error.
    """
    raise RuntimeError(message)


DEMO_FUNCTIONS = [add_numbers, convert_temperature, days_between, slugify, word_stats, explode]


def load_tools_from_file(path: str, only: list[str] | None = None) -> list[Tool]:
    """Import a Python file and wrap its public functions."""
    file = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(file.stem, file)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(file.parent))
    spec.loader.exec_module(module)
    funcs = [f for n, f in vars(module).items()
             if inspect.isfunction(f) and f.__module__ == module.__name__
             and not n.startswith("_") and (only is None or n in only)]
    if not funcs:
        raise SystemExit(f"no public functions found in {path}")
    return [Tool(f) for f in funcs]


# --------------------------------------------------------------------------- #
# The protocol layer
# --------------------------------------------------------------------------- #

class McpServer:
    """Handles one JSON-RPC message at a time. No I/O in here, so it is easy to test."""

    def __init__(self, tools: list[Tool], protocol: str = "both"):
        names = [t.name for t in tools]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise SystemExit(f"duplicate tool names: {sorted(dupes)}")
        self.tools = {t.name: t for t in tools}
        self.protocol = protocol            # "legacy", "modern" or "both"
        self.legacy_initialized = False

    # -- helpers ------------------------------------------------------------- #
    @staticmethod
    def error(req_id, code, message, data=None):
        err = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    @staticmethod
    def ok(req_id, result):
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _modern_result(self, result: dict, cacheable: bool = False) -> dict:
        out = {"resultType": "complete", **result}
        out["_meta"] = {**out.get("_meta", {}),
                        META_SERVER: {"name": SERVER_NAME, "version": SERVER_VERSION}}
        if cacheable:
            out["ttlMs"] = 60_000
            out["cacheScope"] = "public"
        return out

    # -- entry point --------------------------------------------------------- #
    def handle(self, message):
        """Return a response dict, or None for notifications."""
        if isinstance(message, list):
            return self.error(None, INVALID_REQUEST, "batch requests are not supported")
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return self.error(None, INVALID_REQUEST, "not a JSON-RPC 2.0 message")
        method = message.get("method")
        req_id = message.get("id")
        is_notification = "id" not in message
        if "method" not in message:
            return None                      # a response to something; we never send requests
        if not isinstance(method, str):
            return self.error(req_id, INVALID_REQUEST, "method must be a string")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return None if is_notification else self.error(req_id, INVALID_PARAMS, "params must be an object")

        if is_notification:
            if method == "notifications/initialized":
                self.legacy_initialized = True
            return None                      # notifications never get a reply

        meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        if META_VERSION in meta:
            return self._handle_modern(req_id, method, params, meta)
        return self._handle_legacy(req_id, method, params)

    # -- modern era (2026-07-28): stateless ------------------------------------ #
    def _handle_modern(self, req_id, method, params, meta):
        if self.protocol == "legacy":
            return self.error(req_id, METHOD_NOT_FOUND, f"Method not found: {method}")
        requested = meta.get(META_VERSION)
        if requested != MODERN_VERSION:
            return self.error(req_id, UNSUPPORTED_VERSION, "Unsupported protocol version",
                              {"supported": [MODERN_VERSION], "requested": requested})
        if META_CAPS not in meta or not isinstance(meta[META_CAPS], dict):
            return self.error(req_id, INVALID_PARAMS,
                              f"missing {META_CAPS} in _meta (use {{}} for no capabilities)")
        if method == "server/discover":
            return self.ok(req_id, self._modern_result({
                "supportedVersions": [MODERN_VERSION],
                "capabilities": {"tools": {}},
                "instructions": "Small utility functions exposed from Python.",
            }, cacheable=True))
        if method == "tools/list":
            return self.ok(req_id, self._modern_result(
                {"tools": [t.definition() for t in self.tools.values()]}, cacheable=True))
        if method == "tools/call":
            return self._call_tool(req_id, params, modern=True)
        return self.error(req_id, METHOD_NOT_FOUND, f"Method not found: {method}")

    # -- legacy era (initialize handshake) ------------------------------------- #
    def _handle_legacy(self, req_id, method, params):
        if self.protocol == "modern":
            if method == "initialize":
                return self.error(req_id, METHOD_NOT_FOUND, "Method not found: initialize")
            return self.error(req_id, INVALID_PARAMS,
                              f"this server requires {META_VERSION} in params._meta")
        if method == "initialize":
            wanted = params.get("protocolVersion")
            chosen = wanted if wanted in LEGACY_VERSIONS else LEGACY_VERSIONS[0]
            return self.ok(req_id, {
                "protocolVersion": chosen,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            })
        if method == "ping":
            return self.ok(req_id, {})
        if method == "server/discover":
            return self.error(req_id, METHOD_NOT_FOUND, "Method not found: server/discover")
        if method == "tools/list":
            return self.ok(req_id, {"tools": [t.definition() for t in self.tools.values()]})
        if method == "tools/call":
            return self._call_tool(req_id, params, modern=False)
        return self.error(req_id, METHOD_NOT_FOUND, f"Method not found: {method}")

    # -- tools/call (shared) ------------------------------------------------- #
    def _call_tool(self, req_id, params, modern: bool):
        name = params.get("name")
        tool = self.tools.get(name) if isinstance(name, str) else None
        if tool is None:
            # An unknown tool name is a protocol error, not a tool failure.
            return self.error(req_id, INVALID_PARAMS, f"Unknown tool: {name!r}")
        arguments = params.get("arguments") or {}
        is_error = False
        structured = None
        try:
            value = tool.run(arguments)
            if isinstance(value, str):
                text = value
            else:
                text = json.dumps(jsonable_deep(value), ensure_ascii=False)
                if isinstance(value, dict):
                    structured = jsonable_deep(value)
        except ToolInputError as e:
            text, is_error = f"Invalid arguments for {name}: {e}", True
        except Exception as e:                     # the tool itself failed
            text, is_error = f"{type(e).__name__}: {e}", True
            log(f"tool {name} raised:\n{traceback.format_exc()}")
        if len(text) > MAX_RESULT_CHARS:
            text = text[:MAX_RESULT_CHARS] + f"\n[truncated; {len(text)} characters in total]"
            structured = None
        result = {"content": [{"type": "text", "text": text}], "isError": is_error}
        if structured is not None and not is_error:
            result["structuredContent"] = structured
        return self.ok(req_id, self._modern_result(result) if modern else result)


def jsonable_deep(value):
    if isinstance(value, dict):
        return {str(k): jsonable_deep(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable_deep(v) for v in value]
    return jsonable(value)


def serve(server: McpServer):
    """Newline-delimited JSON-RPC over stdin/stdout until stdin closes."""
    log(f"{SERVER_NAME} {SERVER_VERSION}: {len(server.tools)} tool(s), protocol={server.protocol}; waiting on stdin")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as e:
            reply = McpServer.error(None, PARSE_ERROR, f"Parse error: {e}")
        else:
            try:
                reply = server.handle(message)
            except Exception as e:
                log(traceback.format_exc())
                rid = message.get("id") if isinstance(message, dict) else None
                reply = McpServer.error(rid, INTERNAL_ERROR, f"Internal error: {type(e).__name__}")
        if reply is not None:
            sys.stdout.write(json.dumps(reply, ensure_ascii=False, separators=(",", ":")) + "\n")
            sys.stdout.flush()
    log("stdin closed; shutting down")


# --------------------------------------------------------------------------- #
# Demo client: talks to a real subprocess, once per era
# --------------------------------------------------------------------------- #

class StdioClient:
    def __init__(self, cmd):
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.next_id = 1

    def send(self, message, show=True, label=""):
        if show:
            print(f"  -> {label}{json.dumps(message, ensure_ascii=False)}")
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def request(self, method, params=None, show=True):
        rid = self.next_id
        self.next_id += 1
        self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}, show)
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("server closed the connection")
        reply = json.loads(line)
        if show:
            text = json.dumps(reply, ensure_ascii=False)
            print(f"  <- {text if len(text) < 260 else text[:257] + '...'}")
        return reply

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def modern_meta():
    return {"_meta": {META_VERSION: MODERN_VERSION,
                      META_CAPS: {},
                      "io.modelcontextprotocol/clientInfo": {"name": "demo-client", "version": "1.0"}}}


def run_demo(extra_args: list[str]):
    cmd = [sys.executable, str(Path(__file__).resolve())] + extra_args
    print("DEMO: starting this script as a stdio server and talking to it in both protocol eras.\n")

    print("MODERN ERA (2026-07-28): no handshake; the first message is a discovery probe")
    c = StdioClient(cmd + ["--protocol", "both"])
    c.request("server/discover", modern_meta())
    c.request("tools/call", {"name": "convert_temperature", "arguments": {"value": 100, "to": "fahrenheit"},
                             **modern_meta()})
    print("  a tool that fails: the error comes back inside the result, so the model can read it")
    c.request("tools/call", {"name": "explode", "arguments": {"message": "disk full"}, **modern_meta()})
    print("  a bad argument type")
    c.request("tools/call", {"name": "add_numbers", "arguments": {"a": "one", "b": 2}, **modern_meta()})
    print("  a version the server does not know")
    bad = modern_meta()
    bad["_meta"][META_VERSION] = "2099-01-01"
    c.request("tools/list", bad)
    c.close()

    print("\nLEGACY ERA (2025-11-25): the client first tries server/discover, gets an error, then initializes")
    c = StdioClient(cmd + ["--protocol", "legacy"])
    c.request("server/discover", modern_meta())
    c.request("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                             "clientInfo": {"name": "demo-client", "version": "1.0"}})
    c.send({"jsonrpc": "2.0", "method": "notifications/initialized"}, True, "(notification) ")
    c.request("tools/list")
    c.request("tools/call", {"name": "days_between", "arguments": {"start": "2026-01-01", "end": "2026-03-01"}})
    print("  a tool name that does not exist")
    c.request("tools/call", {"name": "delete_everything", "arguments": {}})
    c.close()

    print("\nBoth conversations ran against a real subprocess over stdin/stdout.")
    print("Next: python mcp_tool_wrapper.py --print-config   (to plug it into a local LLM app)")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_tools(args) -> list[Tool]:
    if args.tools:
        return load_tools_from_file(args.tools, args.only)
    funcs = [f for f in DEMO_FUNCTIONS if args.only is None or f.__name__ in args.only]
    if not funcs:
        raise SystemExit("--only matched none of the built-in demo tools")
    return [Tool(f) for f in funcs]


def print_config(args):
    script = str(Path(__file__).resolve())
    command_args = [script]
    if args.tools:
        command_args += ["--tools", str(Path(args.tools).resolve())]
    if args.only:
        command_args += ["--only", *args.only]
    config = {"mcpServers": {"python-tools": {"command": sys.executable, "args": command_args}}}
    print(json.dumps(config, indent=2))
    print("\nPaste the 'python-tools' entry into your client's MCP settings "
          "(for Claude Desktop that is claude_desktop_config.json), then restart the client.", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description="Expose Python functions as an MCP server over stdio.")
    p.add_argument("--tools", metavar="FILE", help="Python file whose public functions become tools (default: built-in demo tools)")
    p.add_argument("--only", nargs="+", metavar="NAME", help="expose only these function names")
    p.add_argument("--protocol", choices=["both", "legacy", "modern"], default="both",
                   help="which MCP era to answer (default: both)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="print the tool definitions and exit")
    mode.add_argument("--call", metavar="NAME", help="run one tool locally and exit")
    mode.add_argument("--print-config", action="store_true", help="print a client configuration snippet")
    mode.add_argument("--demo", action="store_true", help="run a scripted conversation against a subprocess")
    p.add_argument("--args", default="{}", metavar="JSON", help="arguments for --call, as a JSON object")
    args = p.parse_args()

    if args.demo:
        run_demo([])
        return
    if args.print_config:
        print_config(args)
        return

    tools = build_tools(args)
    if args.list:
        print(json.dumps([t.definition() for t in tools], indent=2, ensure_ascii=False))
        return
    if args.call:
        server = McpServer(tools, "legacy")
        try:
            arguments = json.loads(args.args)
        except json.JSONDecodeError as e:
            raise SystemExit(f"--args is not valid JSON: {e}")
        reply = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                               "params": {"name": args.call, "arguments": arguments}})
        if "error" in reply:
            print(f"error: {reply['error']['message']}", file=sys.stderr)
            sys.exit(1)
        result = reply["result"]
        print(result["content"][0]["text"])
        sys.exit(1 if result["isError"] else 0)

    serve(McpServer(tools, args.protocol))


if __name__ == "__main__":
    main()
