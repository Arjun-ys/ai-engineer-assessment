from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

import requests
import uvicorn


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")


def main() -> None:
    ollama_process = ensure_ollama()
    try:
        uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
    finally:
        if ollama_process and ollama_process.poll() is None:
            ollama_process.terminate()


def ensure_ollama() -> subprocess.Popen[str] | None:
    if ollama_ready():
        print("Ollama is already running.")
        return None

    ollama_exe = shutil.which("ollama")
    if not ollama_exe:
        print("Ollama CLI was not found. Install Ollama and run `ollama pull qwen2.5:1.5b`.", file=sys.stderr)
        return None

    env = os.environ.copy()
    env.setdefault("OLLAMA_CONTEXT_LENGTH", "2048")
    env.setdefault("OLLAMA_NUM_PARALLEL", "1")

    print("Starting Ollama...")
    process = subprocess.Popen(
        [ollama_exe, "serve"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )

    for _ in range(30):
        if ollama_ready():
            print("Ollama is ready.")
            return process
        if process.poll() is not None:
            print("Ollama exited before becoming ready.", file=sys.stderr)
            return None
        time.sleep(1)

    print("Ollama did not become ready within 30 seconds. Starting the API anyway.", file=sys.stderr)
    return process


def ollama_ready() -> bool:
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        return response.ok
    except requests.RequestException:
        return False


if __name__ == "__main__":
    main()

