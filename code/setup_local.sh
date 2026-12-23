#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py setup "$1"
.venv/bin/python reproduce.py verify
