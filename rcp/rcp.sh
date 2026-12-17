#!/usr/bin/env bash
# Local WSL controller. Only the explicit deploy, submit, batch, recover and
# collect subcommands transfer data or create remote state.
set -euo pipefail

fail() { echo "rcp: $*" >&2; exit 1; }
usage() {
  cat <<'HELP'
bash rcp/rcp.sh [--dry-run] init GASPAR
bash rcp/rcp.sh [--dry-run] check | deploy | status | collect
bash rcp/rcp.sh [--dry-run] submit smoke
bash rcp/rcp.sh [--dry-run] submit MODE --smoke-verified
bash rcp/rcp.sh [--dry-run] batch [MODE ...] --smoke-verified
bash rcp/rcp.sh [--dry-run] recover MODE ATTEMPT [--smoke-verified]
bash rcp/rcp.sh [--dry-run] logs MODE [ATTEMPT]
MODE is combined, hidden or ablation. logs and recover also take smoke.
ATTEMPT is a new positive number for recovery. See RUN_RCP.md.
HELP
}

dry=0
if [[ ${1:-} == --dry-run ]]; then dry=1; shift; fi
case ${1:-} in
  -h|--help) usage; exit ;;
  init|check|deploy|status|logs|submit|batch|recover|collect) action=$1; shift ;;
  *) usage >&2; exit 2 ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/.."
config=${QUERYLM_CONFIG:-$PWD/.rcp/querylm.conf}
username='^[a-z][a-z0-9-]{0,15}$'
if [[ $action == init ]]; then
  [[ $# == 1 && $1 =~ $username ]] || fail "init needs your GASPAR username"
  template=rcp/config.example
  source "$template"
  if (( dry )); then
    echo "DRY read UID and GID via ssh $1@$JUMPHOST and create $config"
    exit
  fi
  [[ ! -e $config && ! -L $config ]] || fail "$config already exists, edit it or set QUERYLM_CONFIG to a new path"
  remote_ids=$(ssh "$1@$JUMPHOST" 'id -u && id -g')
  mapfile -t ids <<< "$remote_ids"
  [[ ${#ids[@]} == 2 && ${ids[0]} =~ ^[1-9][0-9]*$ && ${ids[1]} =~ ^[1-9][0-9]*$ ]] ||
    fail "expected two numeric IDs from SSH"
  umask 077
  mkdir -p "$(dirname "$config")"
  set -C
  version="$(date -u +%Y%m%d-%H%M%S)-$RANDOM"
  sed -e "s/^GASPAR=.*/GASPAR=$1/" -e "s/^RCP_UID=.*/RCP_UID=${ids[0]}/" \
    -e "s/^RCP_GID=.*/RCP_GID=${ids[1]}/" -e "s/^VERSION=.*/VERSION=$version/" "$template" > "$config"
  echo "Created $config for release $version"
  exit
fi
if (( dry )) && [[ ! -e $config ]]; then
  echo "DRY using example identity and release for offline preview"
  source rcp/config.example
  GASPAR=example RCP_UID=12345 RCP_GID=12345 VERSION=offline-preview
else
  [[ -f $config ]] || fail "use init GASPAR or copy rcp/config.example to $config and fill it in"
  # shellcheck source=config.example
  source "$config"
fi
[[ $GASPAR =~ $username ]] || fail "invalid GASPAR"
[[ $VERSION =~ ^[a-z0-9][a-z0-9-]{0,22}[a-z0-9]$ ]] || fail "set a unique VERSION (2-24 lowercase letters, digits or internal hyphens)"
for field in PROJECT POOL PVC REMOTE_PARENT; do
  [[ ${!field} =~ ^[a-z0-9][a-z0-9-]*$ ]] || fail "invalid $field"
done
for field in RCP_UID RCP_GID CPUS RANK ALPHA EPOCHS BATCH_TOKENS ACCUM SAVE_EVERY DECISION_WEIGHT ABLATION_WEIGHT; do
  [[ ${!field} =~ ^[1-9][0-9]*$ ]] || fail "expected a positive integer for $field"
done
[[ $GPUS == 1 ]] || fail "these are single-GPU jobs"
[[ $SEED =~ ^[0-9]+$ && $ESTIMATOR_SEED =~ ^[0-9]+$ ]] || fail "invalid seed"
[[ $REVISION == 02b81e48f11cc84ab7f38829c700487aec621f79 ]] || fail "use the labeling revision"
[[ $BUDGET =~ ^(0([.][0-9]+)?|1([.]0+)?)$ ]] || fail "invalid BUDGET, expected a fraction from 0 to 1"
[[ $PENALTY =~ ^[0-9]+([.][0-9]+)?$ && $ABSTAIN =~ ^-?[0-9]+([.][0-9]+)?$ ]] || fail "invalid utility settings"
[[ $MEMORY =~ ^[1-9][0-9]*[MG]i?$ ]] || fail "invalid MEMORY"
[[ $JUMPHOST =~ ^[a-z0-9][a-z0-9.-]+$ && $IMAGE =~ ^[a-zA-Z0-9][a-zA-Z0-9./:_-]+$ ]] || fail "invalid JUMPHOST or IMAGE"
[[ $RESULTS == /* ]] || fail "use an absolute local RESULTS directory"

host="$GASPAR@$JUMPHOST"
home="/home/$GASPAR"
root="$home/$REMOTE_PARENT/$VERSION"
settings=(REVISION RANK ALPHA EPOCHS BATCH_TOKENS ACCUM SAVE_EVERY SEED DECISION_WEIGHT ABLATION_WEIGHT ESTIMATOR_SEED PENALTY BUDGET ABSTAIN)
params=()
for field in "${settings[@]}"; do params+=("$field=${!field}"); done
# Bind submissions to the same resources and settings used in the smoke run.
digest=$(printf '%s\n' "$PROJECT" "$RCP_UID" "$RCP_GID" "$POOL" "$PVC" "$IMAGE" "$CPUS" "$MEMORY" "${params[@]}" | sha256sum)
ready="$root/.ready-${digest%% *}"

run() {
  if (( dry )); then printf 'DRY '; printf '%q ' "$@"; printf '\n'; else "$@"; fi
}
payload() {
  files=(rcp/job.sh requirements-gpu.txt label_with_model.py finetune_lora.py form_test.py
         retrieval/{__init__,data,confidence,value,cost,abstention,run,plots,hidden,robust}.py
         {data,labels}/{train,val,test}.jsonl lora_{dataset,model}/eval_test{.json,_rows.jsonl})
  local f
  for f in rcp data labels retrieval lora_model lora_dataset; do
    [[ ! -L $f ]] || fail "symlinked deployment directory $f"
  done
  for f in "${files[@]}"; do
    [[ -f $f && ! -L $f ]] || fail "missing or symlinked deployment input $f"
  done
}
verify_host() {
  run ssh "$host" "test \$(id -u) = $RCP_UID && test \$(id -g) = $RCP_GID && test \"\$HOME\" = $home && command -v rsync" ||
    fail "check SSH, identity, home mount and rsync"
}
validate_mode() {
  case "$1" in combined|hidden|ablation|smoke) ;; *) fail "unknown mode $1" ;; esac
}
job_name() {
  validate_mode "$1"
  name="ql-$GASPAR-$VERSION-$1"
  if [[ -n $2 ]]; then
    [[ $2 =~ ^[1-9][0-9]{0,2}$ ]] || fail "invalid recovery attempt (1-999)"
    name+="-r$2"
  fi
}
submit_job() {
  local mode=$1 retry=$2 name jobs gate setting
  job_name "$mode" "$retry"
  gate="test -f $ready && test ! -f $root/outputs/$mode/DONE"
  if [[ -n $retry ]]; then gate+=" && test -d $root/claims/${name%-r*}"; fi
  if [[ $mode != smoke ]]; then
    (( verified || dry )) || fail "inspect smoke logs first, then add --smoke-verified"
    gate+=" && test -f $root/outputs/smoke/DONE"
  fi
  if (( dry )); then
    run runai list jobs --project "$PROJECT"
  else
    jobs=$(runai list jobs --project "$PROJECT")
    if grep -Fwq -- "$name" <<< "$jobs"; then fail "job $name already listed"; fi
  fi
  # Atomic per-job reservation also covers two local clients racing to submit.
  run ssh "$host" "$gate && mkdir $root/claims/$name" ||
    fail "check deployment, settings, smoke completion, prior claims and DONE markers"
  local args=(submit --project "$PROJECT" --name "$name" --image "$IMAGE"
    --gpu "$GPUS" --cpu "$CPUS" --memory "$MEMORY" --node-pools "$POOL"
    --run-as-uid "$RCP_UID" --run-as-gid "$RCP_GID"
    --existing-pvc "claimname=$PVC,path=$home"
    --environment "HOME=$home" --environment "PROJECT_DIR=$root")
  for setting in "${params[@]}"; do args+=(--environment "$setting"); done
  if [[ $mode == smoke ]]; then args+=(--interactive); fi
  run runai "${args[@]}" --command -- /bin/bash "$root/rcp/job.sh" "$mode" ||
    fail "submission uncertain for $name, inspect status before recovery"
}
verified=0
if (( $# )) && [[ ${!#} == --smoke-verified ]]; then
  verified=1
  set -- "${@:1:$#-1}"
fi
case $action in
  check|deploy|status|collect) (( $# == 0 )) || fail "unexpected arguments" ;;
esac
case $action in
  check)
    payload
    bash -n rcp/job.sh
    for cmd in ssh rsync runai; do run command -v "$cmd"; done
    verify_host
    run runai list jobs --project "$PROJECT"
    ;;
  deploy)
    payload
    verify_host
    run ssh "$host" "umask 077 && mkdir -p $home/$REMOTE_PARENT && mkdir $root && mkdir $root/claims $root/outputs"
    run rsync --relative --times -- "${files[@]}" "$host:$root/"
    run ssh "$host" "touch $ready"
    ;;
  submit)
    (( $# == 1 )) || fail "submit needs one mode"
    submit_job "$1" ""
    ;;
  batch)
    if (( $# == 0 )); then set -- combined hidden; fi
    declare -A seen=()
    for mode in "$@"; do
      validate_mode "$mode"
      [[ $mode != smoke && ! -v seen[$mode] ]] || fail "duplicate or smoke mode in batch"
      seen[$mode]=1
    done
    for mode in "$@"; do submit_job "$mode" ""; done
    ;;
  recover)
    (( $# == 2 )) && [[ -n $2 ]] || fail "recover needs a mode and a new attempt number"
    submit_job "$1" "$2"
    ;;
  status) run runai list jobs --project "$PROJECT" ;;
  logs)
    (( $# == 1 || $# == 2 )) || fail "logs needs a mode and optionally a recovery number"
    job_name "$1" "${2:-}"
    log_args=()
    if [[ $1 == smoke ]]; then log_args+=(--interactive); fi
    run runai logs "$name" --project "$PROJECT" "${log_args[@]}" --follow
    ;;
  collect)
    run mkdir -p "$RESULTS"
    dest="$RESULTS/$VERSION-XXXXXXXX"
    if (( ! dry )); then dest=$(mktemp -d "$dest"); fi
    run rsync -rt --exclude='*.pt' --exclude='*.npy' --exclude='*.npz' --exclude='*.tmp' --exclude='.lock' -- "$host:$root/outputs/" "$dest/"
    printf 'Local results in %s\n' "$dest"
    ;;
esac
