#!/usr/bin/env python3
"""
manifest_linter.py

Check a tool manifest for problems that make models call tools badly, and
(optionally) compare it against an older manifest to catch breaking changes.

A model only knows what the manifest tells it. Vague descriptions, missing
parameter docs and duplicate names are the most common reasons tool calls go
wrong, so they are worth catching before you ship.

Rules
    ERROR  invalid tool name (must match ^[a-zA-Z0-9_-]{1,64}$)
    ERROR  duplicate tool name
    ERROR  parameters is not an object schema, or "required" lists unknown properties
    WARN   missing or very short tool description
    WARN   vague tool name (run, do, handle, process, helper ...)
    WARN   parameter without a description
    WARN   array without "items", or free-form object without "properties"
    WARN   enum with a single value
    WARN   very long description
    WARN   too many tools (models choose worse among huge lists; configurable)

Breaking changes (with --baseline OLD.json)
    BREAKING  tool removed, parameter removed, type changed, enum value removed,
              new REQUIRED parameter, optional parameter became required
    info      tool added, optional parameter added, description changed

Exit code is 1 when there are errors or breaking changes (and with
--fail-on-warnings, warnings too), so it can gate a CI pipeline.

Usage:
    python manifest_linter.py manifest.json
    python manifest_linter.py manifest.json --baseline last_release.json
    python manifest_linter.py manifest.json --fail-on-warnings --json
    python manifest_linter.py --demo
"""

import argparse
import json
import pathlib
import re
import sys

NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
VAGUE_NAMES = {"run", "do", "go", "execute", "handle", "process", "helper", "tool", "function", "main", "action"}
MIN_DESCRIPTION = 20
LONG_DESCRIPTION = 600


# --------------------------------------------------------------------------
# Lint
# --------------------------------------------------------------------------

def walk_schema(schema, where, findings):
    """Check one parameter schema (recursively) and record findings."""
    if not isinstance(schema, dict):
        return
    types = schema.get("type")
    kinds = types if isinstance(types, list) else [types]

    if "array" in kinds and "items" not in schema and "prefixItems" not in schema:
        findings.append(("WARN", where, "array has no 'items', so the model can't tell what to put inside it"))
    if "object" in kinds and "properties" not in schema and "additionalProperties" not in schema:
        findings.append(("WARN", where, "object has no 'properties', so the model has to guess its keys"))
    if "enum" in schema and len(schema["enum"]) == 1:
        findings.append(("WARN", where, "enum has only one value; this parameter carries no choice"))

    for key, sub in schema.get("properties", {}).items():
        if not isinstance(sub, dict) or not sub.get("description"):
            findings.append(("WARN", f"{where}.{key}", "parameter has no description"))
        walk_schema(sub, f"{where}.{key}", findings)
    if isinstance(schema.get("items"), dict):
        walk_schema(schema["items"], f"{where}[]", findings)
    for option in schema.get("anyOf", []):
        walk_schema(option, where, findings)


def lint(tools, max_tools=20):
    findings = []
    seen = set()

    if len(tools) > max_tools:
        findings.append(("WARN", "(manifest)",
                         f"{len(tools)} tools; models tend to choose worse above ~{max_tools}. "
                         "Consider grouping or only exposing relevant tools per request"))

    for tool in tools:
        name = tool.get("name", "")
        where = name or "(unnamed)"

        if not NAME_RE.match(name):
            findings.append(("ERROR", where, "name must match ^[a-zA-Z0-9_-]{1,64}$"))
        if name in seen:
            findings.append(("ERROR", where, "duplicate tool name"))
        seen.add(name)
        if name.lower() in VAGUE_NAMES:
            findings.append(("WARN", where, "name is too generic to tell the model what the tool does"))

        description = (tool.get("description") or "").strip()
        if not description:
            findings.append(("WARN", where, "missing description"))
        elif len(description) < MIN_DESCRIPTION:
            findings.append(("WARN", where, f"description is very short ({len(description)} characters)"))
        elif len(description) > LONG_DESCRIPTION:
            findings.append(("WARN", where, f"description is very long ({len(description)} characters)"))

        params = tool.get("parameters")
        if not isinstance(params, dict) or params.get("type") != "object":
            findings.append(("ERROR", where, "parameters must be an object schema"))
            continue
        properties = params.get("properties", {})
        for missing in set(params.get("required", [])) - set(properties):
            findings.append(("ERROR", where, f"'required' lists unknown parameter '{missing}'"))

        for key, sub in properties.items():
            if not isinstance(sub, dict) or not sub.get("description"):
                findings.append(("WARN", f"{where}.{key}", "parameter has no description"))
            walk_schema(sub, f"{where}.{key}", findings)
    return findings


# --------------------------------------------------------------------------
# Compare with a baseline
# --------------------------------------------------------------------------

def type_set(schema):
    types = schema.get("type")
    if isinstance(types, list):
        return set(types)
    return {types} if types else set()


def diff(old_tools, new_tools):
    changes = []
    old = {t["name"]: t for t in old_tools}
    new = {t["name"]: t for t in new_tools}

    for name in sorted(old.keys() - new.keys()):
        changes.append(("BREAKING", name, "tool was removed"))
    for name in sorted(new.keys() - old.keys()):
        changes.append(("info", name, "tool was added"))

    for name in sorted(old.keys() & new.keys()):
        o, n = old[name], new[name]
        if (o.get("description") or "") != (n.get("description") or ""):
            changes.append(("info", name, "description changed"))

        old_props = o["parameters"].get("properties", {})
        new_props = n["parameters"].get("properties", {})
        old_req = set(o["parameters"].get("required", []))
        new_req = set(n["parameters"].get("required", []))

        for p in sorted(old_props.keys() - new_props.keys()):
            changes.append(("BREAKING", f"{name}.{p}", "parameter was removed"))
        for p in sorted(new_props.keys() - old_props.keys()):
            if p in new_req:
                changes.append(("BREAKING", f"{name}.{p}", "new REQUIRED parameter; existing callers will fail"))
            else:
                changes.append(("info", f"{name}.{p}", "optional parameter added"))
        for p in sorted(old_props.keys() & new_props.keys()):
            if p in new_req and p not in old_req:
                changes.append(("BREAKING", f"{name}.{p}", "parameter became required"))
            before, after = type_set(old_props[p]), type_set(new_props[p])
            if before and after and before != after:
                changes.append(("BREAKING", f"{name}.{p}",
                                f"type changed from {sorted(before)} to {sorted(after)}"))
            removed = [v for v in old_props[p].get("enum", []) if v not in new_props[p].get("enum", [v])]
            if removed:
                changes.append(("BREAKING", f"{name}.{p}", f"enum value(s) removed: {removed}"))
    return changes


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------

def _tool(name, description, props, required=()):
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(required)}}


DEMO_OLD = [
    _tool("get_weather", "Get the current weather for a city.",
          {"city": {"type": "string", "description": "City name."},
           "unit": {"type": "string", "enum": ["celsius", "fahrenheit", "kelvin"], "description": "Unit."}}, ["city"]),
    _tool("search_orders", "Find orders for a customer.",
          {"customer_id": {"type": "integer", "description": "Customer ID."}}, ["customer_id"]),
    _tool("send_email", "Send an email to a recipient.",
          {"to": {"type": "string", "description": "Recipient address."}}, ["to"]),
]

DEMO_NEW = [
    _tool("get_weather", "Get the current weather for a city.",
          {"city": {"type": "string", "description": "City name."},
           "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Unit."},
           "days": {"type": "integer", "description": "Forecast days."}}, ["city", "days"]),
    _tool("search_orders", "Find orders for a customer.",
          {"customer_id": {"type": "string"},
           "tags": {"type": "array"}}, ["customer_id"]),
    _tool("run", "Does stuff", {"payload": {"type": "object"}}, ["payload"]),
    _tool("get-invoice!", "Fetch an invoice by its number.", {}, ["number"]),
]


def main():
    parser = argparse.ArgumentParser(description="Lint a tool manifest and detect breaking changes.")
    parser.add_argument("manifest", nargs="?", help="Manifest JSON file to check")
    parser.add_argument("--baseline", default=None, help="Older manifest to compare against")
    parser.add_argument("--max-tools", type=int, default=20, help="Warn above this many tools (default: 20)")
    parser.add_argument("--fail-on-warnings", action="store_true", help="Exit 1 on warnings too")
    parser.add_argument("--json", action="store_true", help="Print findings as JSON")
    parser.add_argument("--demo", action="store_true", help="Run on built-in sample manifests")
    args = parser.parse_args()

    def load(path):
        data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        return data["tools"] if isinstance(data, dict) else data

    if args.demo:
        tools, baseline = DEMO_NEW, DEMO_OLD
        print("DEMO: a deliberately flawed manifest, compared with an older version\n", file=sys.stderr)
    elif args.manifest:
        tools = load(args.manifest)
        baseline = load(args.baseline) if args.baseline else None
    else:
        parser.error("give a manifest file, or use --demo")

    findings = lint(tools, args.max_tools)
    changes = diff(baseline, tools) if baseline is not None else []

    errors = sum(1 for f in findings if f[0] == "ERROR")
    warnings = sum(1 for f in findings if f[0] == "WARN")
    breaking = sum(1 for c in changes if c[0] == "BREAKING")

    if args.json:
        print(json.dumps({"lint": [dict(zip(("level", "where", "message"), f)) for f in findings],
                          "changes": [dict(zip(("level", "where", "message"), c)) for c in changes]}, indent=2))
    else:
        print(f"LINT: {len(tools)} tool(s), {errors} error(s), {warnings} warning(s)")
        for level, where, message in sorted(findings, key=lambda f: (f[0] != "ERROR", f[1])):
            print(f"  {level:<5} {where}: {message}")
        if baseline is not None:
            print(f"\nCHANGES vs baseline: {breaking} breaking")
            for level, where, message in sorted(changes, key=lambda c: (c[0] != "BREAKING", c[1])):
                print(f"  {level:<8} {where}: {message}")

    failed = errors > 0 or breaking > 0 or (args.fail_on_warnings and warnings > 0)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
