#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cfg=configs/credit_pilot.yaml
python scripts/lowcarbon.py check --config "$cfg"
python -m pytest -q tests/test_lowcarbon.py tests/test_split_credit.py
python scripts/lowcarbon.py train --config "$cfg"
python scripts/lowcarbon.py validate --config "$cfg"
