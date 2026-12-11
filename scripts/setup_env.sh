#!/usr/bin/env bash
set -euo pipefail

# Idempotent environment bootstrap for SwarmHetero v1.0
# Default: ultra-light core (~180 MB, <4s via uv). Set INSTALL_ALGOTUNE=1 to also install AlgoTune solvers.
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

.venv/bin/python tests/test_suite.py
