#!/usr/bin/env python3
"""
tool_call_dispatcher.py

The other half of tool calling: take the tool calls a model sent back,
check them against your manifest, run the matching Python functions, and
produce the result messages in the right provider format.

Models make predictable mistakes: numbers sent as strings, missing required
arguments, invented parameters, tools that don't exist, invalid JSON. This
script catches them BEFORE your function runs, and reports each problem back
in a form the model can act on.

Pipeline for every call:
    1. Parse        accepts OpenAI Chat, OpenAI Responses, Anthropic and a plain
                    [{"name": ..., "arguments": {...}}] list; auto-detected
    2. Allowlist    the tool must be in the manifest AND be a function in your module
    3. Validate     types, required, enum, unknown parameters, nested items
    4. Coerce       "3" -> 3, "true" -> True, a JSON string -> list/dict (disable with --no-coerce)
    5. Run          errors raised by your function become error results, not crashes
    6. Format       results are returned as ready-to-append provider messages

Only functions named in the manifest can ever be called; the model never
chooses an arbitrary function or attribute.

NOTE: --tools IMPORTS your module, which runs its top-level code. Only use
modules you trust. Calls run one after another with no timeout; add your own
limits for slow or risky tools.

Usage:
    python tool_call_dispatcher.py --tools my_tools.py --manifest manifest.json --calls response.json
    python tool_call_dispatcher.py --demo
    python tool_call_dispatcher.py --demo --demo-format anthropic
"""

import argparse
import asyncio
import importlib.util
import inspect
import json
import pathlib
import re
import sys
import tempfile

MISSING = object()


# --------------------------------------------------------------------------
# Parsing tool calls from different provider shapes
# --------------------------------------------------------------------------

def parse_calls(data):
    """Return (format_name, [call dicts]) where a call is {id, name, arguments, parse_error}."""
    fmt = "simple"
    if isinstance(data, dict):
        if "choices" in data:
            data = data["choices"][0]["message"]
        if "tool_calls" in data:
            items, fmt = data["tool_calls"] or [], "openai"
        elif isinstance(data.get("content"), list):
            items, fmt = data["content"], "anthropic"
        elif isinstance(data.get("output"), list):
            items, fmt = data["output"], "openai-responses"
        else:
            items = [data]
    else:
        items = data

    calls = []
    for index, item in enumerate(items):
        kind = item.get("type")
        if kind == "tool_use":
            fmt = "anthropic"
            call_id, name, raw = item.get("id"), item.get("name"), item.get("input", {})
        elif kind == "function_call":
            fmt = "openai-responses"
            call_id, name, raw = item.get("call_id"), item.get("name"), item.get("arguments", "{}")
        elif "function" in item:
            fmt = "openai"
            call_id, name, raw = item.get("id"), item["function"].get("name"), item["function"].get("arguments", "{}")
        elif "name" in item:
            call_id, name = item.get("id"), item["name"]
            raw = item.get("arguments", item.get("input", {}))
        else:
            continue  # e.g. a text block in an Anthropic response

        arguments, parse_error = raw, None
        if isinstance(raw, str):
            try:
                arguments = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError as exc:
                arguments, parse_error = {}, f"arguments are not valid JSON ({exc.msg} at position {exc.pos})"
        if parse_error is None and not isinstance(arguments, dict):
            arguments, parse_error = {}, "arguments must be a JSON object"
        calls.append({"id": call_id or f"call_{index}", "name": name, "arguments": arguments,
                      "parse_error": parse_error})
    return fmt, calls


# --------------------------------------------------------------------------
# Validation and coercion
# --------------------------------------------------------------------------

def type_matches(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "array":
        return isinstance(value, list)
    if kind == "object":
        return isinstance(value, dict)
    if kind == "null":
        return value is None
    return True


def describe(value):
    if value is None:
        return "null"
    return {bool: "boolean", int: "integer", float: "number", str: "string",
            list: "array", dict: "object"}.get(type(value), type(value).__name__)


def coerce(value, kinds):
    """Fix the usual small model mistakes. Returns MISSING when it can't help."""
    if isinstance(value, str):
        text = value.strip()
        if "string" in kinds:
            return MISSING
        if "integer" in kinds and re.fullmatch(r"[+-]?\d+", text):
            return int(text)
        if "number" in kinds and re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", text):
            return float(text)
        if "boolean" in kinds and text.lower() in ("true", "false"):
            return text.lower() == "true"
        if "null" in kinds and text.lower() in ("null", "none"):
            return None
        if ("array" in kinds and text.startswith("[")) or ("object" in kinds and text.startswith("{")):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return MISSING
    if isinstance(value, float) and "integer" in kinds and value.is_integer():
        return int(value)
    return MISSING


def validate(value, schema, path, errors, notes, allow_coerce):
    """Check `value` against `schema`. Returns the (possibly coerced) value."""
    if not schema:
        return value

    if "anyOf" in schema:
        for option in schema["anyOf"]:
            trial_errors, trial_notes = [], []
            result = validate(value, option, path, trial_errors, trial_notes, allow_coerce)
            if not trial_errors:
                notes.extend(trial_notes)
                return result
        errors.append(f"{path}: value matches none of the allowed types")
        return value

    declared = schema.get("type")
    kinds = declared if isinstance(declared, list) else ([declared] if declared else [])

    if kinds and not any(type_matches(value, k) for k in kinds):
        fixed = coerce(value, kinds) if allow_coerce else MISSING
        if fixed is MISSING:
            errors.append(f"{path}: expected {' or '.join(kinds)}, got {describe(value)}")
            return value
        notes.append(f"{path}: converted {json.dumps(value)} to {json.dumps(fixed)}")
        value = fixed

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: must be one of {schema['enum']}, got {json.dumps(value)}")

    if isinstance(value, dict):
        properties = schema.get("properties")
        if properties is not None:
            extra = schema.get("additionalProperties")
            for name in schema.get("required", []):
                if name not in value:
                    errors.append(f"{path}.{name}: required parameter is missing" if path != "$"
                                  else f"{name}: required parameter is missing")
            checked = {}
            for name, item in value.items():
                child = name if path == "$" else f"{path}.{name}"
                if name in properties:
                    checked[name] = validate(item, properties[name], child, errors, notes, allow_coerce)
                elif isinstance(extra, dict):
                    checked[name] = validate(item, extra, child, errors, notes, allow_coerce)
                elif extra is True:
                    checked[name] = item
                else:
                    errors.append(f"{child}: unknown parameter (allowed: {', '.join(properties) or 'none'})")
            value = checked
        elif isinstance(schema.get("additionalProperties"), dict):
            value = {k: validate(v, schema["additionalProperties"], f"{path}.{k}", errors, notes, allow_coerce)
                     for k, v in value.items()}

    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        value = [validate(item, schema["items"], f"{path}[{i}]", errors, notes, allow_coerce)
                 for i, item in enumerate(value)]
    return value


# --------------------------------------------------------------------------
# Running tools
# --------------------------------------------------------------------------

def load_module(path):
    path = pathlib.Path(path).resolve()
    name = f"_tools_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def to_text(result):
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, default=str)
    except (TypeError, ValueError):
        return str(result)


def dispatch(call, schemas, module, allow_coerce=True):
    """Run one call. Returns {"id", "name", "ok", "output", "notes"}."""
    outcome = {"id": call["id"], "name": call["name"], "ok": False, "output": "", "notes": []}

    if call["parse_error"]:
        outcome["output"] = f"Invalid tool call: {call['parse_error']}. Send the arguments as a JSON object."
        return outcome

    name = call["name"]
    func = getattr(module, name, None) if name in schemas and not str(name).startswith("_") else None
    if func is None or not inspect.isfunction(func):
        available = sorted(n for n in schemas if not str(n).startswith("_"))
        outcome["output"] = f"Unknown tool '{name}'. Available tools: {', '.join(available)}"
        return outcome

    errors, notes = [], []
    arguments = validate(call["arguments"], schemas[name], "$", errors, notes, allow_coerce)
    outcome["notes"] = notes
    if errors:
        outcome["output"] = f"Invalid arguments for {name}: " + "; ".join(errors)
        return outcome

    try:
        result = asyncio.run(func(**arguments)) if inspect.iscoroutinefunction(func) else func(**arguments)
    except Exception as exc:  # the tool's bug should not crash the agent loop
        outcome["output"] = f"{name} failed: {exc.__class__.__name__}: {exc}"
        return outcome

    outcome["ok"], outcome["output"] = True, to_text(result)
    return outcome


# --------------------------------------------------------------------------
# Formatting results for the provider
# --------------------------------------------------------------------------

def format_results(fmt, outcomes):
    """Return what to append to the conversation, in the provider's format."""
    if fmt == "openai":
        return [{"role": "tool", "tool_call_id": o["id"], "content": o["output"]} for o in outcomes]
    if fmt == "openai-responses":
        return [{"type": "function_call_output", "call_id": o["id"], "output": o["output"]} for o in outcomes]
    if fmt == "anthropic":
        blocks = [{"type": "tool_result", "tool_use_id": o["id"], "content": o["output"],
                   **({} if o["ok"] else {"is_error": True})} for o in outcomes]
        return [{"role": "user", "content": blocks}]  # all results go in ONE user message
    return [{"id": o["id"], "name": o["name"], "ok": o["ok"], "output": o["output"]} for o in outcomes]


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------

DEMO_MODULE = '''
def get_weather(city: str, unit: str = "celsius") -> str:
    """Get the current weather for a city."""
    return f"21 degrees {unit} in {city}"

def add(a: int, b: int) -> int:
    """Add two whole numbers."""
    return a + b

def divide(a: float, b: float) -> float:
    """Divide a by b."""
    return a / b
'''


def _params(props, required):
    return {"type": "object", "properties": props, "required": required}


DEMO_MANIFEST = {"tools": [
    {"name": "get_weather", "description": "Get the current weather for a city.",
     "parameters": _params({"city": {"type": "string"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"])},
    {"name": "add", "description": "Add two whole numbers.",
     "parameters": _params({"a": {"type": "integer"}, "b": {"type": "integer"}}, ["a", "b"])},
    {"name": "divide", "description": "Divide a by b.",
     "parameters": _params({"a": {"type": "number"}, "b": {"type": "number"}}, ["a", "b"])},
]}

# (tool name, arguments, what we expect to see)
DEMO_CALLS = [
    ("get_weather", {"city": "Paris"}, "a normal, valid call"),
    ("add", {"a": "3", "b": 4}, "a number sent as a string"),
    ("get_weather", {"unit": "kelvin"}, "missing city and an invalid enum value"),
    ("add", {"a": 1, "b": 2, "c": 3}, "an invented parameter"),
    ("delete_everything", {}, "a tool that doesn't exist"),
    ("divide", {"a": 1, "b": 0}, "the tool itself raises an error"),
    ("add", '{"a": 1,', "arguments that are not valid JSON"),
]


def demo_calls_as(fmt):
    def arg_string(args):
        return args if isinstance(args, str) else json.dumps(args)

    if fmt == "anthropic":
        return {"role": "assistant", "content": [
            {"type": "text", "text": "I'll run those."},
            *[{"type": "tool_use", "id": f"toolu_{i}", "name": n,
               "input": a if isinstance(a, dict) else {}} for i, (n, a, _) in enumerate(DEMO_CALLS)]]}
    if fmt == "openai-responses":
        return {"output": [{"type": "function_call", "call_id": f"call_{i}", "name": n,
                            "arguments": arg_string(a)} for i, (n, a, _) in enumerate(DEMO_CALLS)]}
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": arg_string(a)}}
        for i, (n, a, _) in enumerate(DEMO_CALLS)]}


def main():
    parser = argparse.ArgumentParser(description="Validate and run model tool calls, then format the results.")
    parser.add_argument("--tools", help="Python file containing your tool functions")
    parser.add_argument("--manifest", help="Manifest JSON describing the allowed tools")
    parser.add_argument("--calls", help="JSON file: the model's response, or a list of calls")
    parser.add_argument("--no-coerce", action="store_true", help="Reject wrongly typed values instead of fixing them")
    parser.add_argument("--output", default=None, help="Write the result messages to this file")
    parser.add_argument("--demo", action="store_true", help="Run a built-in scenario (no files needed)")
    parser.add_argument("--demo-format", choices=["openai", "openai-responses", "anthropic"], default="openai",
                        help="Provider shape used for the demo's tool calls")
    args = parser.parse_args()

    expectations = []
    if args.demo:
        folder = pathlib.Path(tempfile.mkdtemp())
        (folder / "demo_tools.py").write_text(DEMO_MODULE, encoding="utf-8")
        module = load_module(folder / "demo_tools.py")
        manifest, data = DEMO_MANIFEST, demo_calls_as(args.demo_format)
        expectations = [e for _, _, e in DEMO_CALLS]
        print(f"DEMO: seven tool calls in {args.demo_format} format, most of them flawed on purpose\n")
    else:
        if not (args.tools and args.manifest and args.calls):
            parser.error("give --tools, --manifest and --calls, or use --demo")
        module = load_module(args.tools)
        manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
        data = json.loads(pathlib.Path(args.calls).read_text(encoding="utf-8"))

    tools = manifest["tools"] if isinstance(manifest, dict) else manifest
    schemas = {t["name"]: t["parameters"] for t in tools}
    fmt, calls = parse_calls(data)

    outcomes = []
    for i, call in enumerate(calls):
        outcome = dispatch(call, schemas, module, allow_coerce=not args.no_coerce)
        outcomes.append(outcome)
        status = "OK   " if outcome["ok"] else "ERROR"
        label = f"  ({expectations[i]})" if expectations else ""
        print(f"[{status}] {call['name']}{label}")
        for note in outcome["notes"]:
            print(f"         fixed: {note}")
        print(f"         -> {outcome['output']}")

    messages = format_results(fmt, outcomes)
    print(f"\nDetected format: {fmt}. Messages to append to the conversation:")
    print(json.dumps(messages, indent=2))
    if args.output:
        pathlib.Path(args.output).write_text(json.dumps(messages, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
