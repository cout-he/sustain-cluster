#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cfg=configs/formal_stage1.yaml
python scripts/lowcarbon.py check --config "$cfg"
python -m pytest -q tests/test_lowcarbon.py tests/test_split_credit.py tests/test_cooling_v3.py
python scripts/lowcarbon.py train --config "$cfg"
python scripts/lowcarbon.py validate --config "$cfg"
