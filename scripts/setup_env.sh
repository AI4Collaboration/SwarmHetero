#!/usr/bin/env bash
set -euo pipefail

# Install only the default study and numerical analysis unless extras are requested.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -x ".venv/bin/python" ]; then
  uv venv .venv
fi

extras=()
if [[ "${INSTALL_ALGOTUNE:-0}" == 1 ]]; then extras+=(algotune); fi
if [[ "${INSTALL_ADRS:-0}" == 1 ]]; then extras+=(adrs); fi
if [[ "${INSTALL_PLOTS:-0}" == 1 ]]; then extras+=(plots); fi
target=.
if (( ${#extras[@]} )); then target=".[$(IFS=,; echo "${extras[*]}")]"; fi
uv pip install --python .venv/bin/python -e "$target"

# Offline checks only. The legacy integration suite provisions external datasets.
.venv/bin/python scripts/run.py --verify
.venv/bin/python -m unittest discover -s tests
