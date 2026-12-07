#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
elif [ -f ".venv/Scripts/activate" ]; then
    source .venv/Scripts/activate
fi

python -m experiments.run --exp E1,E2s,E7,E3a,E6 --jobs 8
python -m experiments.run --exp E3b --jobs 6
python -m experiments.run --exp E2,E4 --jobs 4
python -m experiments.summarize

if [ -t 0 ]; then
  read -r -p "Nhấn Enter để tiếp tục..."
fi