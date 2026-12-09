#!/usr/bin/env bash
set -euo pipefail

# One-command setup & launch script for MacBook Air M2 / Apple Silicon
cd "$(dirname "$0")"

echo "=== AeroSpaceGuard-SLM: MacBook Air M2 Setup & Launcher ==="
echo "Checking Python 3..."
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate

echo "Installing lightweight Python packages (flask, psutil, requests)..."
python3 -m pip install --upgrade pip -q
python3 -m pip install flask psutil requests -q

echo "Building synthetic SFT dataset (240 examples, zero 2024 holdout leakage)..."
python3 scripts/build_sft_dataset.py

echo "Running unit & Flask endpoint integration tests..."
python3 -m unittest discover -s tests -v

echo "Running May & October 2024 replay benchmark..."
python3 scripts/evaluate_replay.py

echo ""
echo "Starting offline dashboard at http://127.0.0.1:5050 ..."
python3 app.py
