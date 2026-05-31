#!/usr/bin/env python3
"""One command to run the whole thing.

    python run.py

It installs the few things it needs (only if missing), serves the API with the
prebuilt console UI, and opens your browser. No venv or extra steps required.
Runs fully offline on the mock provider; set GENAI_PROVIDER + an API key to use
real models, or GENAI_STORE=pgvector / GENAI_CACHE=redis for the Docker stack.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
import threading
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # so `api.main` and `genai_platform` import without install

PORT = int(os.getenv("PORT", "8000"))
URL = f"http://localhost:{PORT}"


def ensure_deps() -> None:
    needed = []
    for mod, pkg in [("fastapi", "fastapi"), ("uvicorn", "uvicorn[standard]")]:
        try:
            importlib.import_module(mod)
        except ImportError:
            needed.append(pkg)
    if not needed:
        return
    print(f"First run: installing {', '.join(needed)} (one time) ...")
    cmd = [sys.executable, "-m", "pip", "install", "-q", *needed]
    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError:
        # Some systems require this flag (PEP 668 managed environments).
        subprocess.check_call(cmd + ["--break-system-packages"])


def main() -> None:
    ensure_deps()
    threading.Timer(1.6, lambda: webbrowser.open(URL)).start()
    print(f"\n  GenAI Platform console  ->  {URL}")
    print("  (press Ctrl+C to stop)\n")
    import uvicorn

    uvicorn.run("api.main:app", host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
