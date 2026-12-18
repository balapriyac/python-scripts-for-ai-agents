
# 5 Python Scripts for Turning Existing Automation into AI Agents

Take the ~boring~ simple automation scripts you already have (file mover, CSV summary, log grep, cleanup dictionary) and give each an LLM "brain" at the one step that needs judgment, with plain-code checks in front of the model. Each script also runs offline in a demo mode so you can see the whole workflow first.


## Requirements

- Python 3.10+
- Standard library only, except:
  - `csv_profiler_agent.py` needs `pandas` (`pip install pandas`)
  - `smart_file_sorter.py` reads PDFs if `pypdf` is installed (`pip install pypdf`); text formats work without it
- **No API key is needed to try anything.** `--demo` / `--mock` use a built-in keyword-based stand-in for the model. It shows how the workflow behaves; it is not real intelligence.


