#!/usr/bin/env bash
# Run from any directory. No real service connections or GPU model loads.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p .local-checks
export TMPDIR="$PWD/.local-checks" MPLCONFIGDIR="$PWD/.local-checks/mpl"
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
python_bin=${PYTHON_BIN:-.venv/bin/python}
"$python_bin" -m compileall -q ./*.py retrieval tests
for file in rcp/*.sh tests/*.sh; do bash -n "$file"; done
"$python_bin" -m unittest discover -v
bash tests/test_rcp.sh
