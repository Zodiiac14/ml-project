#!/usr/bin/env bash
# Offline only. The CLI, SSH, rsync and container Python all resolve to stubs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
for script in rcp/{config.example,rcp.sh,job.sh} tests/test_rcp.sh; do bash -n "$script"; done
export sandbox
sandbox=$(mktemp -d "$PWD/.rcp-check.XXXXXXXX")
trap 'rm -rf -- "$sandbox"' EXIT
export QUERYLM_CONFIG="$sandbox/config" TRACE="$sandbox/trace"
mkdir -p "$sandbox"/{tools,rcp,retrieval,data,labels,lora_model,lora_dataset}
cp rcp/{config.example,rcp.sh,job.sh} "$sandbox/rcp/"
cd "$sandbox"
touch requirements-gpu.txt label_with_model.py finetune_lora.py form_test.py \
  retrieval/{__init__,data,confidence,value,cost,abstention,run,plots,hidden,robust}.py \
  {data,labels}/{train,val,test}.jsonl lora_{dataset,model}/eval_test{.json,_rows.jsonl} \
  .env credentials.txt retrieval/secret.py labels/cache.jsonl
cat > config <<'CFG'
source "$sandbox/rcp/config.example"
GASPAR=localtest
RCP_UID=12345
RCP_GID=9876
VERSION=offline1
RESULTS="$sandbox/local"
CFG
cat > tools/ssh <<'MOCK'
#!/usr/bin/env bash
set -eu
echo "ssh $*" >> "$TRACE"
[[ "$1" == localtest@jumphost.rcp.epfl.ch ]]
if [[ "$2" == 'id -u && id -g' ]]; then printf '12345\n9876\n'; exit; fi
[[ "$2" == *'id -u'* ]] && exit 0
# Run only the generated fixture filesystem checks in the temporary tree.
cmd=${2//\/home\/localtest/$sandbox}
[[ "$cmd" != *'/home/localtest/'* ]]
bash -ec "$cmd"
MOCK
cat > tools/rsync <<'MOCK'
#!/usr/bin/env bash
echo "rsync $*" >> "$TRACE"
MOCK
cat > tools/runai <<'MOCK'
#!/usr/bin/env bash
echo "runai $*" >> "$TRACE"
if [[ "$1" == list ]]; then echo "${LISTED:-}"; fi
MOCK
cat > tools/python <<'MOCK'
#!/usr/bin/env bash
echo "python $*" >> "$TRACE"
if [[ "$1" == - ]]; then python3 -c 'import sys; compile(sys.stdin.read(), "job.sh", "exec")' || exit 1; fi
if [[ -n ${FAIL_ON:-} && "$*" == *"$FAIL_ON"* ]]; then exit 2; fi
MOCK
chmod +x tools/*
export PATH="$sandbox/tools:$PATH"
ctl() { bash rcp/rcp.sh "$@"; }
reject() {
  if "$@" > "$sandbox/rejected" 2>&1; then echo "unexpected success $*" >&2; exit 1; fi
}
for cmd in ssh rsync runai python; do [[ $(command -v "$cmd") == "$sandbox/tools/$cmd" ]]; done
ctl --dry-run check
ctl --dry-run deploy > preview
grep -q 'labels/train.jsonl' preview
grep -q 'retrieval/hidden.py' preview
if grep -Eq 'credentials|secret.py|cache.jsonl|\.env|\.venv|\.git|config.example' preview; then exit 1; fi
ctl --dry-run submit smoke > preview
grep -q -- '--interactive' preview
ctl --dry-run batch > preview
[[ $(grep -c 'runai submit' preview) == 2 ]]
[[ ! -e $TRACE ]]
echo 'VERSION=../invalid' >> config
reject ctl --dry-run deploy
echo 'VERSION=offline1' >> config
reject ctl batch smoke
reject ctl batch combined combined
reject ctl submit unknown
reject ctl recover smoke 0
reject ctl submit combined
[[ ! -e $TRACE ]]

QUERYLM_CONFIG="$sandbox/fresh" ctl init localtest
grep -q '^RCP_UID=12345$' fresh
grep -q '^RCP_GID=9876$' fresh
QUERYLM_CONFIG="$sandbox/fresh" reject ctl init localtest
ctl check
reject ctl submit smoke
ctl deploy
reject ctl deploy
reject ctl recover smoke 1
ctl submit smoke
reject ctl submit smoke
reject ctl batch --smoke-verified
grep -q 'runai submit .*--node-pools a100-40g.*--interactive .*job.sh smoke' "$TRACE"
[[ $(grep -c 'runai submit' "$TRACE") == 1 ]]

set -a
source config
set +a
export PROJECT_DIR="$sandbox/$REMOTE_PARENT/$VERSION"
job() { HOME="$sandbox" bash rcp/job.sh "$1"; }
reject job combined
FAIL_ON='finetune_lora.py train' reject job smoke
[[ ! -e $PROJECT_DIR/outputs/smoke/DONE ]]
ctl recover smoke 1
job smoke
[[ -f $PROJECT_DIR/outputs/smoke/DONE ]]
grep -q 'train .*--eval-split val .*--max-train-examples 32' "$TRACE"
if grep -q 'eval-split test' "$TRACE"; then exit 1; fi
reject ctl submit combined
LISTED='ql-localtest-offline1-combined Running' reject ctl submit combined --smoke-verified
echo 'SEED=2' >> config
reject ctl submit combined --smoke-verified
echo 'SEED=0' >> config
ctl batch --smoke-verified
ctl submit ablation --smoke-verified
[[ $(grep -c 'runai submit' "$TRACE") == 5 ]]
FAIL_ON='retrieval.hidden' reject job hidden
if grep -Fq 'python -m retrieval.run --hidden' "$TRACE"; then exit 1; fi
ctl recover hidden 1 --smoke-verified
ctl logs hidden 1
ctl status
for mode in combined hidden ablation; do
  job "$mode"
  [[ -f $PROJECT_DIR/outputs/$mode/DONE ]]
  reject ctl recover "$mode" 2 --smoke-verified
done
grep -q 'retrieval.run --hidden .*--output' "$TRACE"
grep -q 'retrieval.robust --adapter .*adapter.pt' "$TRACE"
grep -q 'outputs/ablation --decision-weight 1 ' "$TRACE"
grep -q 'finetune_lora.py eval .*--eval-split test' "$TRACE"
grep -q 'runai logs ql-localtest-offline1-hidden-r1' "$TRACE"
ctl collect
grep -q 'rsync .*--exclude=\*.pt .*outputs/' "$TRACE"
grep -q -- '--seed 17 --penalty 0.05 --budget 0.5 --abstain 0.15' "$TRACE"
echo 'BUDGET=1.1' >> config
reject ctl --dry-run batch
echo 'RCP offline checks passed'
