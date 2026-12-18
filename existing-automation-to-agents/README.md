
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

