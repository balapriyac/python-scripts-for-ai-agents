
# 5 Python Scripts for Turning Existing Automation into AI Agents

Take the ~boring~ simple automation scripts you already have (file mover, CSV summary, log grep, cleanup dictionary) and give each an LLM "brain" at the one step that needs judgment, with plain-code checks in front of the model. Each script also runs offline in a demo mode so you can see the whole workflow first.


## Requirements

- Python 3.10+
- Standard library only, except:
  - `csv_profiler_agent.py` needs `pandas` (`pip install pandas`)
  - `smart_file_sorter.py` reads PDFs if `pypdf` is installed (`pip install pypdf`); text formats work without it
- **No API key is needed to try anything.** `--demo` / `--mock` use a built-in keyword-based stand-in for the model. It shows how the workflow behaves; it is not real intelligence.


## Scripts

| Script | What it does |
|--------|---------------|
| `smart_file_sorter.py` | Reads text files and PDFs and sorts them into folders by content. Dry run by default, with undo and a content cache. |
| `csv_profiler_agent.py` | Answers plain-English questions about a CSV by having a model write pandas code, checking it, and running it in a limited subprocess. |
| `log_root_cause_analyzer.py` | Clusters error messages in a log, orders them by onset, and summarizes the likely root cause. Optional webhook alert and exit status 2. |
| `smart_value_normalizer.py` | Standardizes messy category columns (rules first, then the model on distinct values only) through a reviewable mapping file. |
| `mcp_tool_wrapper.py` | Exposes plain Python functions as an MCP server over stdio, supporting both the older handshake style and the newer stateless style. |

## Quick Start

Say you have all the scripts in a `scripts` folder:

```bash
# See each script work with built-in sample data (no key, no network)
python scripts/smart_file_sorter.py --demo
python scripts/csv_profiler_agent.py --demo
python scripts/log_root_cause_analyzer.py --demo
python scripts/smart_value_normalizer.py --demo
python scripts/mcp_tool_wrapper.py --demo

# Real use, with a local model
python scripts/smart_file_sorter.py ~/Downloads --dest ~/Sorted --provider openai --model llama3.1
python scripts/smart_file_sorter.py ~/Downloads --dest ~/Sorted --provider openai --model llama3.1 --apply
python scripts/smart_file_sorter.py --undo ~/Sorted/sort_log.json

python scripts/csv_profiler_agent.py sales.csv "Total revenue by region?"
python scripts/log_root_cause_analyzer.py app.log --alert-threshold 50 --webhook https://hooks.example/abc

python scripts/smart_value_normalizer.py customers.csv --column city          # proposes a mapping file
python scripts/smart_value_normalizer.py customers.csv --column city --apply  # writes customers.clean.csv

python scripts/mcp_tool_wrapper.py --tools my_tools.py --print-config
```

Each script supports `-h` / `--help` for the full list of options. The model scripts share the options `--mock`, `--provider {anthropic,openai}`, `--model` and `--base-url`.

