#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python3 -m py_compile scripts/verify_baseline.py
python3 scripts/verify_baseline.py --report evidence/concept-smoke/report.json
