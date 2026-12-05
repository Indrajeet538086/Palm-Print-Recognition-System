#!/usr/bin/env bash
# One-click setup (Linux / macOS / WSL). Needs any Python 3.8+ to start; it fetches 3.11 itself if needed.
cd "$(dirname "$0")" || exit 1
PY=$(command -v python3 || command -v python)
if [ -z "$PY" ]; then
  echo "Python was not found. On Ubuntu/WSL:  sudo apt update && sudo apt install -y python3 python3-venv"
  exit 1
fi
exec "$PY" setup_environment.py "$@"
