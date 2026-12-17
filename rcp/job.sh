#!/usr/bin/env bash
# In-container entry point for rcp.sh. One scheduled job owns all its stages.
set -euo pipefail
umask 077
mode=${1:?missing job mode}
case "$mode" in smoke|combined|ablation|hidden) ;; *) echo "unknown job mode" >&2; exit 2 ;; esac
cd "${PROJECT_DIR:?expected Run:ai environment}"
out="$PROJECT_DIR/outputs/$mode"
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || { echo "cannot lock output directory $out" >&2; exit 1; }
if [[ -f $out/DONE ]]; then echo "$mode already finished"; exit 0; fi
if [[ $mode != smoke && ! -f outputs/smoke/DONE ]]; then echo "smoke incomplete" >&2; exit 1; fi

exec > >(tee -a "$out/job.log") 2>&1
trap 'echo "$(date -u) $mode exit=$?"' EXIT
echo "$(date -u) starting $mode on $(hostname)"
export USER="${HOME##*/}" LOGNAME="${HOME##*/}" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
# Keep concurrent installs separate. The image supplies CUDA PyTorch.
export PYTHONUSERBASE="$PROJECT_DIR/.deps/$mode" HF_HOME="$HOME/.cache/huggingface"
python -m pip install --user --quiet --no-warn-script-location --break-system-packages -r requirements-gpu.txt
python - <<'PY'
import torch, transformers, numpy, matplotlib
if not torch.cuda.is_available():
    raise SystemExit("no CUDA device")
print("GPU", torch.cuda.get_device_name(), "torch", torch.__version__, "transformers", transformers.__version__,
      "numpy", numpy.__version__, "matplotlib", matplotlib.__version__)
PY

if [[ $mode == hidden ]]; then
  python -m retrieval.hidden --output "$out/hidden" --revision "$REVISION"
  python -m retrieval.run --hidden "$out/hidden" --output "$out/results" \
    --seed "$ESTIMATOR_SEED" --penalty "$PENALTY" --budget "$BUDGET" --abstain "$ABSTAIN"
else
  weight=$DECISION_WEIGHT
  if [[ $mode == ablation ]]; then weight=$ABLATION_WEIGHT; fi
  common=(--revision "$REVISION" --device cuda --seed "$SEED")
  train=(--label-source combined --out-dir "$out" --decision-weight "$weight"
    --rank "$RANK" --alpha "$ALPHA" --eval-split val)
  if [[ $mode == smoke ]]; then
    # Exercise imports of downstream entry points before long training starts.
    for module in retrieval.hidden retrieval.run retrieval.robust; do
      python -m "$module" --help >/dev/null
    done
    train+=(--max-train-examples 32 --max-val-examples 16 --epochs 1 --accum 1
      --batch-tokens 1024 --save-every 1 --eval-max 16 --log-every 1)
  else
    train+=(--epochs "$EPOCHS" --accum "$ACCUM" --batch-tokens "$BATCH_TOKENS" --save-every "$SAVE_EVERY")
  fi
  python finetune_lora.py train "${common[@]}" "${train[@]}"
  python - "$out" <<'PY'
import json, sys, torch
from pathlib import Path
out = Path(sys.argv[1])
ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
metrics = json.loads((out / "eval_val.json").read_text())
if not (ck["step"] > 0 and metrics["n_gradable"] > 0 and (out / "adapter.pt").stat().st_size):
    raise SystemExit("missing optimizer steps, adapter or gradable validation results")
if not all(torch.isfinite(t).all() for layer in ck["weights"].values() for t in layer.values()):
    raise SystemExit("nonfinite checkpoint")
print("Verified checkpoint at step", ck["step"], "and validation on", metrics["n_gradable"], "gradable questions")
PY
  if [[ $mode != smoke ]]; then
    python finetune_lora.py eval "${common[@]}" --adapter "$out" --eval-split test --batch-tokens "$BATCH_TOKENS"
    if [[ $mode == combined ]]; then
      python -m retrieval.robust --adapter "$out/adapter.pt" --output "$out/paired.json" --revision "$REVISION"
    fi
  fi
fi
touch "$out/DONE"
echo "SUCCESS $mode"
