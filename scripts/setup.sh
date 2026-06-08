#!/usr/bin/env bash
# One-line setup script for EvoMemEval
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
echo "Setting up EvoMemEval in ${ROOT_DIR}"

PY=python3
if command -v python3 >/dev/null 2>&1; then
  PY=python3
elif command -v python >/dev/null 2>&1; then
  PY=python
fi

${PY} -m venv ${ROOT_DIR}/.venv
source ${ROOT_DIR}/.venv/bin/activate
pip install --upgrade pip
if [ -f "${ROOT_DIR}/requirements.txt" ]; then
  pip install -r "${ROOT_DIR}/requirements.txt"
else
  echo "requirements.txt not found in project root; please create one or install dependencies manually."
fi

# Create .env from .env.sample if missing
if [ -f "${ROOT_DIR}/.env.sample" ] && [ ! -f "${ROOT_DIR}/.env" ]; then
  cp "${ROOT_DIR}/.env.sample" "${ROOT_DIR}/.env"
  echo "Created .env from .env.sample — please fill in your API keys."
fi

echo "Setup complete. Activate with: source ${ROOT_DIR}/.venv/bin/activate"
