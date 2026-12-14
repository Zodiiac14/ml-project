#!/usr/bin/env bash
# Runs INSIDE the RCP GPU job (rcp/submit.ps1 starts it). Not meant to be run on your laptop.
#
#   bash rcp/run_labeling.sh selfcheck|pilot|full|merge|lora|lora-check|form-test [extra options for the script]
#
#   selfcheck  4 built-in questions + the batching / KV-cache checks
#   pilot      selfcheck, then 30 questions per source from the val split -> labels_pilot/
#   full       all splits -> labels/  (resumes from finished shards if the job was restarted;
#              with NUM_WORKERS/WORKER_ID set, this job does only its share and the last one merges)
#   merge      only combine finished shards into labels/ (if the automatic merge did not happen)
#   lora       LoRA fine-tuning on labels/ (LABEL_SOURCE=dataset|model) -> lora_<source>/, then evaluation
#   lora-check LoRA smoke test on the pilot labels: adapters attach, work, and a few steps learn
#   form-test  do the routers (lora_dataset/, lora_model/) follow the content or the form of a question?
#              -> form_test/  (a few minutes, no Wikipedia)
#
# Everything is kept in your RCP home (a persistent volume): the Python packages (~/.local),
# the model and datasets (~/.cache/huggingface), data/ and the labels.
set -uo pipefail

MODE="${1:-pilot}"
shift || true
if [ -n "${LOG_FILE:-}" ]; then          # copy all output into a log file in your RCP home
  mkdir -p "$(dirname "$LOG_FILE")"
  exec > >(tee -a "$LOG_FILE") 2>&1
fi
cd "${PROJECT_DIR:-$(dirname "$0")/..}" || { echo "project folder not found"; exit 1; }
export PYTHONUNBUFFERED=1
# generic images have no user entry for your UID: give Python/PyTorch a user name via the environment
export USER="${USER:-$(basename "$HOME")}" LOGNAME="${LOGNAME:-$(basename "$HOME")}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
UA="querylm-when-to-search/0.1 (EPFL student project; ${CONTACT_EMAIL:-no contact given})"

echo "== $(date) | mode=$MODE | $(hostname) | $(python --version 2>&1) | $(pwd)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "!! no GPU visible"

echo "== Python packages (installed once into $HOME/.local, reused by later jobs)"
# pinned to fit NVIDIA's pytorch:25.05 image (numpy 1.26, pyarrow < 20): newer datasets/pyarrow need numpy 2
PKGS=("transformers==4.56.0" "datasets==3.6.0" "requests" "pyarrow<20" "numpy<2")
python -m pip install --user --quiet --no-warn-script-location --break-system-packages "${PKGS[@]}" \
  || python -m pip install --user --quiet --no-warn-script-location "${PKGS[@]}" \
  || { echo "!! pip install failed"; exit 1; }

echo "== Internet access (model download and Wikipedia search)"
python - <<'EOF' || exit 1
import sys
import urllib.request

ok = True
for url in ("https://huggingface.co/api/models/Kausp11/querylm-dclm-1.4b",
            "https://en.wikipedia.org/w/api.php?action=query&meta=siteinfo&format=json"):
    host = url.split("/")[2]
    try:
        urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "querylm-check/0.1"}), timeout=20)
        print(f"   ok  {host}")
    except Exception as e:
        ok = False
        print(f"   NO ACCESS  {host}: {e}")
if not ok:
    print("!! The job cannot reach the internet. Ask supportrcp@epfl.ch how to download models/data from jobs.")
sys.exit(0 if ok else 1)
EOF

if [ ! -f data/train.jsonl ]; then
  echo "== Building the datasets with collect_datasets.py"
  python collect_datasets.py --out-dir data || exit 1
fi

case "$MODE" in
  selfcheck)
    python label_with_model.py --self-check --user-agent "$UA" "$@" ;;
  pilot)
    python label_with_model.py --self-check --user-agent "$UA" \
    && python label_with_model.py --splits val --limit-per-source 30 --out-dir labels_pilot --user-agent "$UA" "$@" ;;
  full)
    WORKER_ARGS=()
    if [ "${NUM_WORKERS:-1}" -gt 1 ]; then   # one of several parallel jobs (submit.ps1 -Workers N)
      WORKER_ARGS=(--num-workers "$NUM_WORKERS" --worker-id "${WORKER_ID:-0}")
    fi
    python label_with_model.py --out-dir labels --user-agent "$UA" "${WORKER_ARGS[@]}" "$@" ;;
  merge)
    python label_with_model.py --out-dir labels --merge-only "$@" ;;
  lora)
    LS="${LABEL_SOURCE:-dataset}"   # dataset or model (submit.ps1 -LabelSource)
    [ -f labels/train.jsonl ] || { echo "!! labels/train.jsonl not found: the labeling run (-Mode full) must finish first"; exit 1; }
    python finetune_lora.py train --label-source "$LS" --out-dir "lora_$LS" "$@" ;;
  lora-check)
    python finetune_lora.py check --labels-dir labels_pilot "$@" ;;
  form-test)
    for a in lora_dataset lora_model; do
      [ -f "$a/adapter.pt" ] || { echo "!! $a/adapter.pt not found: run both lora trainings first"; exit 1; }
    done
    python form_test.py --adapters lora_dataset lora_model "$@" ;;
  *)
    echo "!! unknown mode '$MODE' (use selfcheck, pilot, full, merge, lora, lora-check or form-test)"; exit 2 ;;
esac
status=$?
echo "== $(date) | finished with exit code $status"
exit $status
