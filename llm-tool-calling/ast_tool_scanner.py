#!/usr/bin/env python3
"""
ast_tool_scanner.py

Scan a whole folder of Python files and build a tool manifest WITHOUT
importing or running any of them.

The script reads each file as text, parses it with Python's `ast` module,
and works out tool names, descriptions, parameter types and defaults from
the syntax tree alone. That makes it safe to run on unfamiliar or
half-finished code, and it works even when a file's dependencies aren't
installed (importing would fail).

By default every public module-level function becomes a tool. To opt in
explicitly instead, mark functions with a decorator and pass its name:

    @tool
    def get_weather(city: str) -> str: ...

    python ast_tool_scanner.py src/ --only-decorated tool

Limits (because nothing is executed): custom classes are only understood
when they are Enums defined in the same file, and defaults must be
literals. Anything else is left unconstrained and reported as a warning.

Usage:
    python ast_tool_scanner.py src/
    python ast_tool_scanner.py src/ --only-decorated tool --output manifest.json
    python ast_tool_scanner.py --demo
"""

import argparse
import ast
import fnmatch
import inspect
import json
import pathlib
import re
import sys
import tempfile

MISSING = object()
SKIP_DIRS = {"__pycache__", "node_modules", "site-packages", "build", "dist", "venv", "env"}
DEFAULT_EXCLUDES = ["test_*.py", "*_test.py", "conftest.py", "setup.py", "__init__.py"]
SECTION_ARGS = {"args", "arguments", "parameters", "params"}
SECTION_OTHER = {"returns", "return", "raises", "yields", "example", "examples", "note", "notes"}

SIMPLE_TYPES = {
    "str": {"type": "string"}, "int": {"type": "integer"}, "float": {"type": "number"},
    "bool": {"type": "boolean"}, "None": {"type": "null"}, "Any": {},
    "datetime": {"type": "string", "format": "date-time"}, "date": {"type": "string", "format": "date"},
    "Path": {"type": "string"}, "PurePath": {"type": "string"},
}
ARRAY_NAMES = {"list", "List", "Sequence", "Iterable", "set", "Set", "frozenset", "FrozenSet"}
UNIQUE_NAMES = {"set", "Set", "frozenset", "FrozenSet"}
DICT_NAMES = {"dict", "Dict", "Mapping"}


# --------------------------------------------------------------------------
# Docstrings (same rules as schema_from_function.py)
# --------------------------------------------------------------------------

def parse_docstring(doc):
    if not doc:
        return "", {}
    lines = inspect.cleandoc(doc).splitlines()
    summary, params = [], {}
    section, current, param_indent = None, None, None
    for line in lines:
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        header = stripped[:-1].lower() if stripped.endswith(":") else ""
        if indent == 0 and header in SECTION_ARGS:
            section, current, param_indent = "args", None, None
            continue
        if indent == 0 and header in SECTION_OTHER:
            section, current = "other", None
            continue
        sphinx = re.match(r":param\s+(?:\S+\s+)?(\w+):\s*(.*)", stripped)
        if sphinx:
            section, current = "sphinx", sphinx.group(1)
            params[current] = sphinx.group(2)
            continue
        if re.match(r":(returns?|raises?|rtype|type)\b", stripped):
            section, current = "other", None
            continue
        if section is None:
            summary.append(stripped)
        elif section == "args":
            if not stripped:
                continue
            if param_indent is None:
                param_indent = indent
            match = re.match(r"\*{0,2}(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)", stripped)
            if match and indent <= param_indent:
                current = match.group(1)
                params[current] = match.group(2)
            elif current:
                params[current] += " " + stripped
        elif section == "sphinx" and current and stripped:
            params[current] += " " + stripped
    return " ".join(" ".join(summary).split()), {k: " ".join(v.split()) for k, v in params.items()}


# --------------------------------------------------------------------------
# Annotation syntax tree -> JSON Schema
# --------------------------------------------------------------------------

def make_nullable(schema):
    schema = dict(schema)
    if isinstance(schema.get("type"), str):
        schema["type"] = [schema["type"], "null"]
        if "enum" in schema and None not in schema["enum"]:
            schema["enum"] = schema["enum"] + [None]
        return schema
    return {"anyOf": [schema, {"type": "null"}]}


def json_type(value):
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    return "null"


def jsonable(value):
    """True if the value can be written as strict JSON (rules out bytes, sets, NaN and so on)."""
    try:
        json.dumps(value, allow_nan=False)
        return True
    except (TypeError, ValueError):
        return False


def type_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def flatten_union(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return flatten_union(node.left) + flatten_union(node.right)
    return [node]


def union_schema(members, enums, warnings, where):
    non_null = [m for m in members if not (isinstance(m, ast.Constant) and m.value is None)]
    has_null = len(non_null) < len(members)
    schemas = [annotation_schema(m, enums, warnings, where) for m in non_null]
    if len(schemas) == 1:
        return make_nullable(schemas[0]) if has_null else schemas[0]
    return {"anyOf": schemas + ([{"type": "null"}] if has_null else [])}


def annotation_schema(node, enums, warnings, where):
    if node is None:
        return {}
    if isinstance(node, ast.Constant):
        if node.value is None:
            return {"type": "null"}
        if isinstance(node.value, str):  # a quoted forward reference such as "Priority"
            try:
                return annotation_schema(ast.parse(node.value, mode="eval").body, enums, warnings, where)
            except SyntaxError:
                pass
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return union_schema(flatten_union(node), enums, warnings, where)
    elif isinstance(node, (ast.Name, ast.Attribute)):
        name = type_name(node)
        if name in SIMPLE_TYPES:
            return dict(SIMPLE_TYPES[name])
        if name in ARRAY_NAMES:
            return {"type": "array", **({"uniqueItems": True} if name in UNIQUE_NAMES else {})}
        if name in DICT_NAMES:
            return {"type": "object"}
        if name in ("tuple", "Tuple"):
            return {"type": "array"}
        if name in enums:
            values = enums[name]["values"]
            kinds = {json_type(v) for v in values}
            return {"enum": values, **({"type": kinds.pop()} if len(kinds) == 1 else {})}
    elif isinstance(node, ast.Subscript):
        base = type_name(node.value)
        inner = node.slice
        elements = inner.elts if isinstance(inner, ast.Tuple) else [inner]
        if base == "Optional":
            return make_nullable(annotation_schema(elements[0], enums, warnings, where))
        if base == "Union":
            return union_schema(elements, enums, warnings, where)
        if base == "Literal":
            try:
                values = [ast.literal_eval(e) for e in elements]
            except ValueError:
                warnings.append(f"{where}: Literal with non-literal values, left unconstrained")
                return {}
            if not jsonable(values):
                warnings.append(f"{where}: Literal values can't be written as JSON, left unconstrained")
                return {}
            kinds = {json_type(v) for v in values}
            return {"enum": values, **({"type": kinds.pop()} if len(kinds) == 1 else {})}
        if base == "Annotated":
            schema = annotation_schema(elements[0], enums, warnings, where)
            for meta in elements[1:]:
                if isinstance(meta, ast.Constant) and isinstance(meta.value, str):
                    return {**schema, "description": meta.value}
            return schema
        if base in ARRAY_NAMES:
            schema = {"type": "array", "items": annotation_schema(elements[0], enums, warnings, where)}
            if base in UNIQUE_NAMES:
                schema["uniqueItems"] = True
            return schema
        if base in ("tuple", "Tuple"):
            if len(elements) == 2 and isinstance(elements[1], ast.Constant) and elements[1].value is Ellipsis:
                return {"type": "array", "items": annotation_schema(elements[0], enums, warnings, where)}
            return {"type": "array",
                    "prefixItems": [annotation_schema(e, enums, warnings, where) for e in elements],
                    "minItems": len(elements), "maxItems": len(elements)}
        if base in DICT_NAMES:
            schema = {"type": "object"}
            if len(elements) == 2:
                schema["additionalProperties"] = annotation_schema(elements[1], enums, warnings, where)
            return schema
    warnings.append(f"{where}: unsupported annotation `{ast.unparse(node)}`, left unconstrained")
    return {}


# --------------------------------------------------------------------------
# Scanning
# --------------------------------------------------------------------------

def find_enums(tree):
    """Enum classes defined in this file whose members are all literals.

    Returns {class name: {"values": [...], "members": {member name: value}}}.
    """
    enums = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(type_name(b) in ("Enum", "IntEnum", "StrEnum") for b in node.bases):
            members = {}
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    try:
                        members[stmt.targets[0].id] = ast.literal_eval(stmt.value)
                    except ValueError:
                        members = None
                        break
            if members and jsonable(list(members.values())):
                enums[node.name] = {"values": list(members.values()), "members": members}
    return enums


def decorator_names(func):
    names = set()
    for dec in func.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        name = type_name(target)
        if name:
            names.add(name)
    return names


def exported_names(tree):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            try:
                return set(ast.literal_eval(node.value))
            except ValueError:
                return None
    return None


def function_to_tool(func, enums, rel_path, warnings):
    name = func.name
    description, param_docs = parse_docstring(ast.get_docstring(func))
    if not description:
        warnings.append(f"{rel_path}:{func.lineno} {name}: no docstring, so the tool has no description")

    a = func.args
    positional = a.posonlyargs + a.args
    pos_defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    params = list(zip(positional, pos_defaults)) + list(zip(a.kwonlyargs, a.kw_defaults))

    properties, required = {}, []
    for arg, default in params:
        if arg.arg in ("self", "cls"):
            continue
        schema = annotation_schema(arg.annotation, enums, warnings, f"{name}.{arg.arg}")
        if "description" not in schema and arg.arg in param_docs:
            schema["description"] = param_docs[arg.arg]
        if default is None:
            required.append(arg.arg)
        else:
            try:
                value = ast.literal_eval(default)
            except ValueError:
                value = MISSING
                if (isinstance(default, ast.Attribute) and isinstance(default.value, ast.Name)
                        and default.value.id in enums):  # e.g. Status.OPEN, an Enum defined in this file
                    value = enums[default.value.id]["members"].get(default.attr, MISSING)
            # A default we can't evaluate (a call, a variable) still means "optional"; we just can't record it.
            if value is not MISSING and value is not None:
                if jsonable(value):
                    schema["default"] = value
                else:
                    warnings.append(f"{name}.{arg.arg}: default {value!r} can't be written as JSON, not recorded")
        properties[arg.arg] = schema
    for extra in (a.vararg, a.kwarg):
        if extra:
            warnings.append(f"{name}: skipped *{extra.arg}; tools need named parameters")

    parameters = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    return {"name": name, "description": description, "parameters": parameters,
            "source": f"{rel_path}:{func.lineno}"}


def python_files(root, excludes):
    if root.is_file():
        yield root
        return
    for path in sorted(root.rglob("*.py")):
        relative_parts = path.relative_to(root).parts[:-1]
        if any(p in SKIP_DIRS or p.startswith(".") for p in relative_parts):
            continue
        if any(fnmatch.fnmatch(path.name, pattern) for pattern in excludes):
            continue
        yield path


def scan(root, only_decorated=None, excludes=None):
    root = pathlib.Path(root)
    base = root if root.is_dir() else root.parent
    tools, warnings, seen = [], [], {}

    for path in python_files(root, DEFAULT_EXCLUDES if excludes is None else excludes):
        rel = path.relative_to(base).as_posix()
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeDecodeError) as exc:
            warnings.append(f"{rel}: skipped, could not parse ({exc.__class__.__name__}: {exc})")
            continue

        enums, exported = find_enums(tree), exported_names(tree)
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("_"):
                continue
            if exported is not None and node.name not in exported:
                continue
            if only_decorated and only_decorated not in decorator_names(node):
                continue
            tool = function_to_tool(node, enums, rel, warnings)
            if tool["name"] in seen:
                warnings.append(f"duplicate tool name '{tool['name']}' in {rel} and {seen[tool['name']]}")
            seen[tool["name"]] = rel
            tools.append(tool)
    return {"tools": tools}, warnings


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------

DEMO_FILES = {
    "weather.py": '''
from typing import Literal

def get_weather(city: str, unit: Literal["celsius", "fahrenheit"] = "celsius") -> str:
    """Get the current weather for a city.

    Args:
        city: City name, for example "Paris".
        unit: Temperature unit to report in.
    """
    ...
''',
    "orders.py": '''
import enum
from typing import Annotated, Optional

import some_library_that_is_not_installed   # importing this file would crash; scanning is fine

class Status(enum.Enum):
    OPEN = "open"
    SHIPPED = "shipped"

async def search_orders(customer_id: int, status: Status = Status.OPEN, tags: list[str] | None = None,
                        limit: Annotated[int, "Maximum orders to return"] = 10) -> list:
    """Find orders for a customer.

    Args:
        customer_id: Numeric customer ID.
        status: Only return orders with this status.
        tags: Only return orders carrying all of these tags.
    """
    raise RuntimeError("never executed by the scanner")

def _private(x): ...
''',
    "test_orders.py": "def test_something(): ...\n",
    "broken.py": "def oops(:\n",
}


def main():
    parser = argparse.ArgumentParser(description="Build a tool manifest by statically scanning Python files.")
    parser.add_argument("path", nargs="?", help="A folder (scanned recursively) or a single .py file")
    parser.add_argument("--only-decorated", default=None, metavar="NAME",
                        help="Only include functions decorated with @NAME")
    parser.add_argument("--exclude", action="append", default=None, metavar="GLOB",
                        help=f"File name pattern to skip (repeatable). Default: {', '.join(DEFAULT_EXCLUDES)}")
    parser.add_argument("--output", default=None, help="Write the manifest to this file (default: print)")
    parser.add_argument("--demo", action="store_true", help="Run on a built-in sample project")
    args = parser.parse_args()

    if args.demo:
        folder = pathlib.Path(tempfile.mkdtemp())
        for name, source in DEMO_FILES.items():
            (folder / name).write_text(source, encoding="utf-8")
        target = folder
        print(f"DEMO: scanning a sample project in {folder}\n"
              "(one file imports a missing library and one has a syntax error)", file=sys.stderr)
    elif args.path:
        target = args.path
    else:
        parser.error("give a folder or file, or use --demo")

    manifest, warnings = scan(target, args.only_decorated, args.exclude)
    text = json.dumps(manifest, indent=2)
    if args.output:
        pathlib.Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {len(manifest['tools'])} tool(s) to {args.output}", file=sys.stderr)
    else:
        print(text)
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)


if __name__ == "__main__":
    main()
