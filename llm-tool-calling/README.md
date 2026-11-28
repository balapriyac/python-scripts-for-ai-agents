# 5 Useful Python Scripts to Automate Your LLM Tool Calling Workflow

Stop hand-writing JSON schemas for function calling. These scripts read your Python functions (names, docstrings, type hints, defaults), generate tool manifests, export them for different providers, lint them, and safely run the calls a model sends back.


## Requirements

- Python 3.11+
- **No packages to install and no API key.** Every script uses only the standard library and runs entirely offline.

## Scripts

| Script | What it does |
|--------|---------------|
| `schema_from_function.py` | Imports a Python file and generates a tool manifest from its functions' signatures and docstrings. |
| `ast_tool_scanner.py` | Scans a folder and builds a manifest without importing or running any code. |
| `manifest_exporter.py` | Exports a manifest as OpenAI (Chat / Responses), Anthropic or MCP tool definitions, with optional OpenAI strict mode. |
| `manifest_linter.py` | Lints a manifest for quality problems and detects breaking changes against an older version. |
| `tool_call_dispatcher.py` | Validates a model's tool calls, runs the matching functions, and formats the results for the provider. |

## Quick Start

```bash
# See each script work with built-in sample data
python schema_from_function.py --demo
python ast_tool_scanner.py --demo
python manifest_exporter.py --demo --format anthropic
python manifest_linter.py --demo
python tool_call_dispatcher.py --demo
python tool_call_dispatcher.py --demo --demo-format anthropic

# The full pipeline on your own code
python ast_tool_scanner.py src/ --only-decorated tool --output manifest.json
python manifest_linter.py manifest.json --baseline last_release.json
python manifest_exporter.py manifest.json --format openai --strict --output-dir exported/
python tool_call_dispatcher.py --tools src/my_tools.py --manifest manifest.json --calls model_response.json
```

Each script supports `-h` / `--help` for the full list of options.

## The Manifest Format

All scripts share one neutral format, so they chain together:

```json
{
  "tools": [
    {
      "name": "get_weather",
      "description": "Get the current weather for a city.",
      "parameters": {
        "type": "object",
        "properties": {
          "city": {"type": "string", "description": "City name."},
          "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"}
        },
        "required": ["city"]
      },
      "source": "weather.py:3"
    }
  ]
}
```

`parameters` is standard JSON Schema. `source` is informational and is dropped on export.


## Writing Functions That Generate Good Schemas

```python
def get_weather(city: str, unit: Literal["celsius", "fahrenheit"] = "celsius") -> str:
    """Get the current weather for a city.

    Args:
        city: City name, for example "Paris".
        unit: Temperature unit to report in.
    """
```

- The first paragraph of the docstring becomes the tool description. Make it say what the tool does and when to use it.
- Describe every parameter under `Args:` (or with `:param name:`). Missing ones are flagged by the linter.
- A parameter with no default is **required**. `Optional[str]` alone does not make it optional; give it a default.
- Use `Literal[...]` or an `Enum` to list the allowed values.

## Notes

- **schema_from_function.py** imports your module, which runs its top-level code. Only use it on code you trust. Use `ast_tool_scanner.py` when you want to inspect code without running it.
- **ast_tool_scanner.py** understands Enums defined in the same file; other custom classes are left unconstrained and reported as warnings. It skips tests, `__init__.py`, virtual environments and build folders by default (change with `--exclude`).
- **manifest_exporter.py** field names are checked against the official Anthropic and OpenAI SDK type definitions, but the exports have not been sent to the live APIs. Provider requirements change, so confirm them in each provider's current documentation. Local servers such as Ollama, vLLM and LM Studio generally accept the `openai` format.
- **manifest_linter.py** exits `1` on errors or breaking changes (and on warnings with `--fail-on-warnings`), so it can gate a CI pipeline.
- **tool_call_dispatcher.py** only runs functions that are both in the manifest and public (no leading underscore) in your module. It runs calls one at a time with no timeout, so add limits for slow or risky tools. Importing your tools module runs its top-level code.
