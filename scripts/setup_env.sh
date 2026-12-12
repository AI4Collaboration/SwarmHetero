#!/usr/bin/env bash
set -euo pipefail

# Install the core by default. Opt in to large numerical dependencies for live AlgoTune runs.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -x ".venv/bin/python" ]; then
  uv venv .venv
fi

if [ "${INSTALL_ALGOTUNE:-0}" = "1" ]; then
  uv pip install --python .venv/bin/python -e ".[algotune]"
else
  uv pip install --python .venv/bin/python -e .
fi

# Offline checks only. The legacy integration suite provisions external datasets.
.venv/bin/python scripts/run.py --verify
.venv/bin/python -m unittest discover -s tests
