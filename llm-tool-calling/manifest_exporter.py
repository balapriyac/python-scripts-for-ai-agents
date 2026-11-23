#!/usr/bin/env python3
"""
manifest_exporter.py

Convert one neutral tool manifest into the formats different providers
expect. Write your tools once, export them everywhere.

    openai             Chat Completions "tools" array
                       (also what Ollama, vLLM, llama.cpp server and LM Studio accept)
    openai-responses   Responses API "tools" array (flat shape)
    anthropic          Messages API "tools" array (uses input_schema)
    mcp                Model Context Protocol tool listing (uses inputSchema)

The input is the manifest produced by schema_from_function.py or
ast_tool_scanner.py:  {"tools": [{"name", "description", "parameters"}, ...]}

--strict (OpenAI formats) rewrites each schema to satisfy OpenAI's
structured-output rules: every property is listed in "required",
additionalProperties is false, and properties that were optional become
nullable. Defaults are moved into the description text so the information
isn't lost. Strict mode can't express free-form objects; those are reported.

Provider rules change over time: check each provider's current docs before
relying on a format in production.

Usage:
    python manifest_exporter.py manifest.json --format anthropic
    python manifest_exporter.py manifest.json --format openai --strict
    python manifest_exporter.py manifest.json --format all --output-dir exported/
    python manifest_exporter.py --demo
"""

import argparse
import copy
import json
import pathlib
import sys

FORMATS = ["openai", "openai-responses", "anthropic", "mcp"]


# --------------------------------------------------------------------------
# Strict-mode rewriting
# --------------------------------------------------------------------------

def make_nullable(schema):
    schema = dict(schema)
    if isinstance(schema.get("type"), str):
        schema["type"] = [schema["type"], "null"]
        if "enum" in schema and None not in schema["enum"]:
            schema["enum"] = schema["enum"] + [None]
        return schema
    if isinstance(schema.get("type"), list):
        if "null" not in schema["type"]:
            schema["type"] = schema["type"] + ["null"]
        return schema
    if "anyOf" in schema:
        if not any(s.get("type") == "null" for s in schema["anyOf"]):
            schema["anyOf"] = schema["anyOf"] + [{"type": "null"}]
        return schema
    return {"anyOf": [schema, {"type": "null"}]}


def strictify(schema, warnings, where):
    schema = copy.deepcopy(schema)
    is_object = schema.get("type") == "object" or "properties" in schema

    if is_object:
        properties = schema.get("properties", {})
        if not properties:
            warnings.append(f"{where}: free-form object can't be expressed in strict mode")
        required = set(schema.get("required", []))
        rewritten = {}
        for name, sub in properties.items():
            sub = strictify(sub, warnings, f"{where}.{name}")
            default = sub.pop("default", None)
            if name not in required:
                sub = make_nullable(sub)
                note = "Optional." + (f" Default: {json.dumps(default)}." if default is not None else "")
                sub["description"] = f"{sub['description']} {note}".strip() if sub.get("description") else note
            rewritten[name] = sub
        schema["properties"] = rewritten
        schema["required"] = list(rewritten)
        schema["additionalProperties"] = False
        return schema

    # A property's own default is folded into its description by the caller above;
    # defaults on nested schemas (array items, anyOf options) are simply dropped.
    if isinstance(schema.get("items"), dict):
        schema["items"] = strictify(schema["items"], warnings, f"{where}[]")
        schema["items"].pop("default", None)
    if "anyOf" in schema:
        schema["anyOf"] = [strictify(s, warnings, where) for s in schema["anyOf"]]
        for option in schema["anyOf"]:
            option.pop("default", None)
    return schema


# --------------------------------------------------------------------------
# Exporters
# --------------------------------------------------------------------------

def load_manifest(path_or_dict):
    data = path_or_dict
    if not isinstance(data, (dict, list)):
        data = json.loads(pathlib.Path(path_or_dict).read_text(encoding="utf-8"))
    tools = data["tools"] if isinstance(data, dict) else data
    for tool in tools:
        for key in ("name", "parameters"):
            if key not in tool:
                raise ValueError(f"tool is missing '{key}': {json.dumps(tool)[:80]}")
    return tools


def export(tools, fmt, strict=False):
    warnings, out = [], []
    for tool in tools:
        name, description = tool["name"], tool.get("description", "")
        parameters = tool["parameters"]
        if strict and fmt in ("openai", "openai-responses"):
            parameters = strictify(parameters, warnings, name)

        if fmt == "openai":
            function = {"name": name, "description": description, "parameters": parameters}
            if strict:
                function["strict"] = True
            out.append({"type": "function", "function": function})
        elif fmt == "openai-responses":
            out.append({"type": "function", "name": name, "description": description,
                        "parameters": parameters, "strict": bool(strict)})
        elif fmt == "anthropic":
            out.append({"name": name, "description": description, "input_schema": parameters})
        elif fmt == "mcp":
            out.append({"name": name, "description": description, "inputSchema": parameters})
        else:
            raise ValueError(f"unknown format '{fmt}'")
    return out, warnings


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------

DEMO_MANIFEST = {"tools": [
    {"name": "get_weather", "description": "Get the current weather for a city.",
     "parameters": {"type": "object", "properties": {
         "city": {"type": "string", "description": "City name, for example \"Paris\"."},
         "unit": {"enum": ["celsius", "fahrenheit"], "type": "string", "default": "celsius",
                  "description": "Temperature unit to report in."}},
         "required": ["city"]},
     "source": "weather.py:3"},
    {"name": "search_orders", "description": "Find orders for a customer.",
     "parameters": {"type": "object", "properties": {
         "customer_id": {"type": "integer", "description": "Numeric customer ID."},
         "tags": {"type": ["array", "null"], "items": {"type": "string"}},
         "limit": {"type": "integer", "default": 10}},
         "required": ["customer_id"]},
     "source": "orders.py:8"},
]}


def main():
    parser = argparse.ArgumentParser(description="Export a neutral tool manifest to provider formats.")
    parser.add_argument("manifest", nargs="?", help="Manifest JSON file")
    parser.add_argument("--format", choices=FORMATS + ["all"], default="openai",
                        help="Output format (default: openai)")
    parser.add_argument("--strict", action="store_true", help="Apply OpenAI strict-mode rules (OpenAI formats only)")
    parser.add_argument("--output-dir", default=None,
                        help="Write one file per format here (required with --format all)")
    parser.add_argument("--demo", action="store_true", help="Export a built-in sample manifest")
    args = parser.parse_args()

    if args.demo:
        tools = load_manifest(DEMO_MANIFEST)
        print("DEMO: exporting a built-in sample manifest", file=sys.stderr)
    elif args.manifest:
        tools = load_manifest(args.manifest)
    else:
        parser.error("give a manifest file, or use --demo")

    formats = FORMATS if args.format == "all" else [args.format]
    if args.format == "all" and not args.output_dir and not args.demo:
        parser.error("--format all needs --output-dir")

    for fmt in formats:
        exported, warnings = export(tools, fmt, args.strict)
        text = json.dumps(exported, indent=2)
        if args.output_dir:
            folder = pathlib.Path(args.output_dir)
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f"tools.{fmt}.json"
            target.write_text(text + "\n", encoding="utf-8")
            print(f"{fmt:<17} {len(exported)} tool(s) -> {target}", file=sys.stderr)
        else:
            if len(formats) > 1:
                print(f"\n===== {fmt} =====")
            print(text)
        for warning in warnings:
            print(f"warning ({fmt}): {warning}", file=sys.stderr)


if __name__ == "__main__":
    main()
