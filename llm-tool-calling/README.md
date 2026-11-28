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




```
