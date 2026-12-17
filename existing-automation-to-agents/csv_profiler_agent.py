#!/usr/bin/env python3
"""
csv_profiler_agent.py

Upgrade a static "print df.describe()" profiling script into an agent you can
simply ASK questions:

    ask> Which region had the highest total revenue?

The agent shows you an automatic profile of the file, then for each question:
    1. sends the model the column names/types (and a few sample rows, unless
       you pass --no-sample-rows), never the whole file
    2. the model writes pandas code that assigns its answer to `result`
    3. the code is CHECKED, shown to you, and (after your OK) run in a
       separate, resource-limited process
    4. if it fails, the error goes back to the model for another try

------------------------------------------------------------------------
READ THIS: executing model-written code is risky
------------------------------------------------------------------------
This script reduces the risk but is NOT a security sandbox:
    - an allow-list check rejects imports, file/network/system access, eval/exec,
      dunder attributes, read_*/to_* methods and similar before anything runs
    - the code runs in a fresh `python -I` process with restricted builtins, an
      empty working directory, no API keys in its environment, a CPU and memory
      limit, a wall-clock timeout, and (on Linux/macOS) a file-size limit of 0
      that makes file writes fail
    - by default YOU approve every piece of code before it runs
Static checks can be bypassed by determined attackers. For untrusted data or
shared machines, run this inside a container or VM, and keep the confirmation on.

Requires: pandas  (pip install pandas)

Usage:
    python csv_profiler_agent.py sales.csv "Total revenue by region?"
    python csv_profiler_agent.py sales.csv                 # interactive questions
    python csv_profiler_agent.py sales.csv --provider openai --model llama3.1 --no-sample-rows
    python csv_profiler_agent.py --demo                    # offline demo
"""

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

MAX_ATTEMPTS = 3


# --------------------------------------------------------------------------
# Language model access (standard library only)
# --------------------------------------------------------------------------

def make_llm(provider, model, base_url=None, api_key=None, timeout=120, max_tokens=1500):
    """Return llm(system, user) -> text. See smart_file_sorter.py for details."""
    if provider == "anthropic":
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            sys.exit("Set ANTHROPIC_API_KEY, or use --provider openai with a local server, or --mock.")
        base = (base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        url = base + "/v1/messages"
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}

        def build(system, user):
            return {"model": model, "max_tokens": max_tokens, "system": system,
                    "messages": [{"role": "user", "content": user}]}

        def parse(data):
            return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    else:
        base = (base_url or os.environ.get("OPENAI_BASE_URL") or "http://localhost:11434/v1").rstrip("/")
        url = base + "/chat/completions"
        key = api_key or os.environ.get("OPENAI_API_KEY", "")
        headers = {"content-type": "application/json", **({"authorization": f"Bearer {key}"} if key else {})}

        def build(system, user):
            return {"model": model, "temperature": 0,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}

        def parse(data):
            return data["choices"][0]["message"]["content"] or ""

    def llm(system, user):
        request = urllib.request.Request(url, data=json.dumps(build(system, user)).encode("utf-8"),
                                         headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return parse(json.loads(response.read()))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"model request failed: HTTP {exc.code}: {exc.read()[:300].decode(errors='replace')}")
        except urllib.error.URLError as exc:
            raise RuntimeError(f"could not reach the model server at {url}: {exc.reason}")

    return llm


def add_llm_args(parser):
    group = parser.add_argument_group("language model")
    group.add_argument("--mock", action="store_true", help="Use a scripted 'model' (offline, no key)")
    group.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic",
                       help="anthropic = Anthropic API; openai = any OpenAI-compatible server such as Ollama")
    group.add_argument("--model", default=None,
                       help="Model name (default: AGENT_MODEL env var / claude-sonnet-5-5, or llama3.1 for --provider openai)")
    group.add_argument("--base-url", default=None, help="Server URL (default for openai: http://localhost:11434/v1)")


# --------------------------------------------------------------------------
# Step 1: the automatic profile (the "legacy" part, no model involved)
# --------------------------------------------------------------------------

def profile_text(df):
    lines = [f"{len(df):,} rows x {len(df.columns)} columns", ""]
    lines.append(f"{'column':<18}{'type':<12}{'missing':>8}{'unique':>9}   summary")
    for col in df.columns:
        series = df[col]
        missing = f"{series.isna().mean():.0%}"
        if str(series.dtype).startswith(("int", "float")):
            summary = f"min {series.min():,.4g}  mean {series.mean():,.4g}  max {series.max():,.4g}"
        else:
            top = series.dropna().astype(str).value_counts().head(3)
            summary = ", ".join(f"{k} ({v})" for k, v in top.items())
        lines.append(f"{col:<18}{str(series.dtype):<12}{missing:>8}{series.nunique():>9}   {summary[:60]}")
    return "\n".join(lines)


def schema_for_model(df, include_samples):
    lines = [f"DataFrame `df` has {len(df)} rows and these columns:"]
    for col in df.columns:
        lines.append(f"- {col} ({df[col].dtype})")
    if include_samples:
        lines.append("\nFirst 3 rows:\n" + df.head(3).to_string(max_colwidth=30))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Step 2: checking model-written code before it runs
# --------------------------------------------------------------------------

FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "open", "input", "globals", "locals", "vars", "dir", "getattr", "setattr",
    "delattr", "breakpoint", "exit", "quit", "help", "memoryview", "type", "object", "super", "print",
    "classmethod", "staticmethod", "property", "callable",
}
FORBIDDEN_ATTRS = {
    "eval", "query", "load", "loads", "save", "savez", "savetxt", "loadtxt", "genfromtxt", "fromfile",
    "tofile", "memmap", "fromregex", "lib", "ctypeslib", "f2py", "distutils", "testing", "io", "core",
    "compat", "util", "api", "plotting", "show", "savefig", "system", "popen", "environ", "getenv",
    "format", "format_map",  # "{0.__class__}".format(x) walks attributes without an underscore attribute node
}
SAFE_TO_METHODS = {"to_dict", "to_list", "to_numpy", "to_frame", "to_datetime", "to_numeric", "to_period",
                   "to_timestamp", "to_timedelta", "to_pydatetime", "to_series", "to_flat_index"}


def check_code(code):
    """Return a list of problems. An empty list means the code passed the checks."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error on line {exc.lineno}: {exc.msg}"]

    problems = []
    assigns_result = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            problems.append("imports are not allowed; `pd` and `np` are already available")
        elif isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Await, ast.Global, ast.Nonlocal)):
            problems.append(f"{type(node).__name__} is not allowed")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                problems.append(f"the name `{node.id}` is not allowed")
            if isinstance(node.ctx, ast.Store) and node.id == "result":
                assigns_result = True
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("_"):
                problems.append(f"attribute `{attr}` is not allowed (no underscore attributes)")
            elif attr in FORBIDDEN_ATTRS:
                problems.append(f"attribute `{attr}` is not allowed")
            elif attr.startswith("read_"):
                problems.append(f"`{attr}` reads files, which is not allowed")
            elif attr.startswith("to_") and attr not in SAFE_TO_METHODS:
                problems.append(f"`{attr}` can write files or is not on the allowed list")
    if not assigns_result:
        problems.append("assign your final answer to a variable named `result`")
    return sorted(set(problems))


# --------------------------------------------------------------------------
# Step 3: running the code in a separate, limited process
# --------------------------------------------------------------------------

SAFE_BUILTINS = ["abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "frozenset",
                 "int", "isinstance", "len", "list", "map", "max", "min", "pow", "range", "reversed", "round",
                 "set", "slice", "sorted", "str", "sum", "tuple", "zip", "ValueError", "KeyError",
                 "TypeError", "IndexError", "ZeroDivisionError", "Exception"]

RUNNER = r'''
import builtins, json, sys, traceback
request = json.loads(sys.stdin.read())
import numpy as np
import pandas as pd
df = pd.read_csv(request["csv"])
namespace = {"__builtins__": {n: getattr(builtins, n) for n in request["builtins"]}, "df": df, "pd": pd, "np": np}

def render(value):
    try:
        if isinstance(value, pd.DataFrame):
            text = value.head(40).to_string(max_cols=20)
            return text + (f"\n... ({len(value)} rows in total)" if len(value) > 40 else "")
        if isinstance(value, pd.Series):
            text = value.head(40).to_string()
            return text + (f"\n... ({len(value)} items in total)" if len(value) > 40 else "")
        if isinstance(value, np.generic):
            value = value.item()
    except Exception:
        pass  # fall back to plain text below rather than losing a correct answer
    return str(value)[:4000]

try:
    exec(compile(request["code"], "<generated>", "exec"), namespace)
    if "result" not in namespace:
        raise NameError("the code never set `result`")
    outcome = {"ok": True, "text": render(namespace["result"])}
except BaseException as exc:
    line = ""
    tb = traceback.extract_tb(exc.__traceback__)
    for frame in reversed(tb):
        if frame.filename == "<generated>":
            line = f" (line {frame.lineno})"
            break
    outcome = {"ok": False, "error": f"{type(exc).__name__}: {exc}{line}"[:600]}
sys.stdout.write("\n@@RESULT@@" + json.dumps(outcome))
'''


def run_code(code, csv_path, timeout=30, memory_mb=2048):
    """Run checked code in a child process. Returns (ok, text_or_error)."""
    def limit_resources():  # runs in the child before it starts (Linux/macOS only)
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (timeout + 2, timeout + 2))
        resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 1024 * 1024, memory_mb * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))  # no file can grow, so writes fail

    environment = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
    if os.name == "nt":
        environment["SystemRoot"] = os.environ.get("SystemRoot", "")
    payload = json.dumps({"csv": str(Path(csv_path).resolve()), "code": code, "builtins": SAFE_BUILTINS})

    with tempfile.TemporaryDirectory() as empty_dir:
        try:
            proc = subprocess.run([sys.executable, "-I", "-B", "-c", RUNNER], input=payload, text=True,
                                  capture_output=True, timeout=timeout, cwd=empty_dir, env=environment,
                                  preexec_fn=limit_resources if os.name == "posix" else None)
        except subprocess.TimeoutExpired:
            return False, f"the code ran longer than {timeout} seconds and was stopped"

    marker = proc.stdout.rfind("@@RESULT@@")
    if marker == -1:
        reason = f"the process ended without an answer (exit code {proc.returncode})"
        if proc.returncode < 0:
            reason += "; it was killed, possibly for exceeding a memory/file limit"
        return False, reason + (f": {proc.stderr.strip().splitlines()[-1][:200]}" if proc.stderr.strip() else "")
    outcome = json.loads(proc.stdout[marker + len("@@RESULT@@"):])
    return (True, outcome["text"]) if outcome["ok"] else (False, outcome["error"])


# --------------------------------------------------------------------------
# Step 4: the agent loop
# --------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a careful data analyst who answers questions about a pandas DataFrame by writing code.
Rules:
- The DataFrame is already loaded as `df`. `pd` (pandas) and `np` (numpy) are available. Do NOT import anything.
- Assign your final answer to a variable named `result` (a number, string, Series or DataFrame).
- No file, network or system access. No reading or writing files. No print(). No eval/exec/query.
- Use only the columns that exist. Keep the code short.
Reply with ONLY one ```python code block."""


def extract_code(reply):
    match = re.search(r"```(?:python)?\s*\n(.*?)```", reply, re.DOTALL)
    return (match.group(1) if match else reply).strip()


def confirm(code):
    print("\nProposed code:\n" + "\n".join("    " + line for line in code.splitlines()))
    try:
        return input("Run this code? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False  # nobody to ask: do not run


def answer_question(question, df, csv_path, llm, args):
    schema = schema_for_model(df, not args.no_sample_rows)
    feedback = ""
    for attempt in range(1, args.max_attempts + 1):
        user = f"{schema}\n\nQuestion: {question}{feedback}"
        code = extract_code(llm(SYSTEM_PROMPT, user))

        problems = check_code(code)
        if problems:
            print(f"\n[attempt {attempt}] code rejected by the safety check: " + "; ".join(problems))
            feedback = (f"\n\nPREVIOUS ATTEMPT FAILED. Your code was rejected: {'; '.join(problems)}.\n"
                        f"Previous code:\n{code}\nFix it using only allowed operations.")
            continue

        if not args.yes and not confirm(code):
            print("Not run.")
            return None
        if args.yes:
            print(f"\n[attempt {attempt}] code:\n" + "\n".join("    " + line for line in code.splitlines()))

        ok, text = run_code(code, csv_path, args.timeout, args.memory_mb)
        if ok:
            if args.save_code:
                with open(args.save_code, "a", encoding="utf-8") as f:
                    f.write(f"# Question: {question}\n{code}\n\n")
            return code, text
        print(f"[attempt {attempt}] the code failed: {text}")
        feedback = (f"\n\nPREVIOUS ATTEMPT FAILED with this error: {text}\n"
                    f"Previous code:\n{code}\nFix the problem.")
    print(f"Giving up after {args.max_attempts} attempt(s).")
    return None


# --------------------------------------------------------------------------
# Offline demo
# --------------------------------------------------------------------------

def make_demo_csv(path):
    import random
    rng = random.Random(7)
    regions, products = ["North", "South", "East", "West"], {"Widget": 12.5, "Gadget": 40.0, "Gizmo": 99.0}
    rows = ["order_id,region,product,units,unit_price,revenue,customer_type"]
    for i in range(1, 61):
        product = rng.choice(list(products))
        units = rng.randint(1, 20)
        price = products[product]
        rows.append(f"{i},{rng.choice(regions)},{product},{units},{price},{round(units * price, 2)},"
                    f"{rng.choice(['new', 'returning'])}")
    Path(path).write_text("\n".join(rows) + "\n", encoding="utf-8")


def make_mock_llm():
    """Scripted model for the demo. The second question starts with a wrong column name on purpose,
    and the third asks for something the safety check refuses."""
    def llm(system, user):
        question = user.split("Question:", 1)[1].splitlines()[0].lower()
        retrying = "PREVIOUS ATTEMPT FAILED" in user
        if "revenue by region" in question:
            code = 'result = df.groupby("region")["revenue"].sum().sort_values(ascending=False)'
        elif "average order value" in question:
            code = ('result = (df.groupby("product")["revenue"].mean().sort_values(ascending=False))'
                    if retrying else
                    'result = df.groupby("product")["price"].mean().sort_values(ascending=False)')
        else:
            code = 'df.to_csv("backup.csv")\nresult = "saved"'
        return f"```python\n{code}\n```"
    return llm


def main():
    parser = argparse.ArgumentParser(description="Ask natural-language questions about a CSV; the agent writes pandas.")
    parser.add_argument("csv", nargs="?", help="CSV file to analyze")
    parser.add_argument("question", nargs="?", help="A question (omit for interactive mode)")
    parser.add_argument("--yes", action="store_true", help="Run generated code without asking first (less safe)")
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS, help="Tries per question (default: 3)")
    parser.add_argument("--timeout", type=int, default=30, help="Seconds before generated code is stopped (default: 30)")
    parser.add_argument("--memory-mb", type=int, default=2048, help="Memory limit for generated code (default: 2048)")
    parser.add_argument("--no-sample-rows", action="store_true",
                        help="Send only column names and types to the model, not example rows")
    parser.add_argument("--explain", action="store_true",
                        help="Also ask the model to describe the result in words (sends the result to the model)")
    parser.add_argument("--save-code", default=None, help="Append every successful snippet to this file")
    parser.add_argument("--demo", action="store_true", help="Run a built-in scenario (offline)")
    add_llm_args(parser)
    args = parser.parse_args()

    try:
        import pandas as pd
    except ImportError:
        sys.exit("This script needs pandas: pip install pandas")

    questions = [args.question] if args.question else []
    if args.demo:
        folder = Path(tempfile.mkdtemp())
        csv_path = folder / "orders.csv"
        make_demo_csv(csv_path)
        args.mock = args.yes = True
        questions = ["What is the total revenue by region, highest first?",
                     "Which product has the highest average order value?",
                     "Save a backup copy of this data to backup.csv"]
        print(f"DEMO: scripted 'model', sample data in {csv_path}")
        print("Question 2 starts with a wrong column name; question 3 asks for something that is not allowed.\n")
    elif args.csv:
        csv_path = Path(args.csv)
        if not csv_path.is_file():
            sys.exit(f"File not found: {csv_path}")
    else:
        parser.error("give a CSV file, or use --demo")

    df = pd.read_csv(csv_path)
    print("PROFILE\n" + profile_text(df))

    if args.mock:
        llm = make_mock_llm()
    else:
        model = args.model or (os.environ.get("AGENT_MODEL", "claude-sonnet-5-5")
                               if args.provider == "anthropic" else "llama3.1")
        llm = make_llm(args.provider, model, args.base_url)

    interactive = not questions
    while True:
        if interactive:
            try:
                question = input("\nask> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if question in ("", "quit", "exit"):
                break
        elif questions:
            question = questions.pop(0)
        else:
            break

        print(f"\nQUESTION: {question}")
        try:
            outcome = answer_question(question, df, csv_path, llm, args)
        except RuntimeError as exc:
            print(f"Model error: {exc}")
            break
        if outcome:
            code, text = outcome
            print(f"\nRESULT:\n{text}")
            if args.explain:
                if args.mock:
                    print("\nEXPLANATION: (mock) " + text.splitlines()[0][:120])
                else:
                    print("\nEXPLANATION: " + llm("Answer the question in 1-3 plain sentences using only the result.",
                                                  f"Question: {question}\n\nResult:\n{text}").strip())
        if not interactive and not questions:
            break


if __name__ == "__main__":
    main()
