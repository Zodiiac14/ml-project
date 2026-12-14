<#
Submits the QueryLM labeling job to the EPFL RCP GPU cluster (Run:ai), from Windows PowerShell.

Before the first use (see the setup steps): runai installed and logged in, default project set
(runai config project <unit>-<gaspar>), and this ML folder copied to ~/querylm in your RCP home.
Fill in the four values in the param block below once (or pass them as -Gaspar, -Uid, ...).

Run from the ML folder:
    powershell -ExecutionPolicy Bypass -File rcp\submit.ps1 -Mode selfcheck
    powershell -ExecutionPolicy Bypass -File rcp\submit.ps1 -Mode pilot
    powershell -ExecutionPolicy Bypass -File rcp\submit.ps1 -Mode full -Workers 3
    powershell -ExecutionPolicy Bypass -File rcp\submit.ps1 -Mode merge     (only if the automatic merge failed)
    powershell -ExecutionPolicy Bypass -File rcp\submit.ps1 -Mode lora-check
    powershell -ExecutionPolicy Bypass -File rcp\submit.ps1 -Mode lora -LabelSource dataset   (or model)
    powershell -ExecutionPolicy Bypass -File rcp\submit.ps1 -Mode form-test   (after both lora runs)
    add -NodePool v100 (or a100-40g) to ask for another GPU type

Then:
    runai list jobs                  status of your jobs
    runai logs <job name> --follow   live output (also saved in ~/querylm/logs/ on RCP)
    runai delete job <job name>      stop a job (it is billed while it runs)

selfcheck / pilot / merge run as INTERACTIVE jobs: guaranteed GPU, never preempted, max 12 hours.
full / lora / lora-check / form-test run as TRAINING jobs: lower priority, can be preempted, but Run:ai restarts
them and they resume (labeling from its finished shards, LoRA from its last checkpoint). With -Workers N, N jobs share the
questions (job w takes every N-th batch) and the last one to finish combines the results.
#>
param(
    [ValidateSet("selfcheck", "pilot", "full", "merge", "lora", "lora-check", "form-test")]
    [string]$Mode = "pilot",
    [string]$Gaspar = "zivic",          # your EPFL (GASPAR) username
    [string]$Uid = "330602",           # your numeric UID: ssh <gaspar>@jumphost.rcp.epfl.ch id
    [string]$Gid = "30215",           # your numeric GID: same command
    [string]$Email = "",           # contact put in the Wikipedia User-Agent
    [string]$ProjectDir = "querylm",                   # folder in your RCP home with the scripts
    [string]$Image = "nvcr.io/nvidia/pytorch:25.05-py3",
    [string]$Gpu = "1",
    [string]$NodePool = "",        # GPU type: v100, a100-40g, default (= A100-80G). Empty: A100-80G
    [int]$Workers = 1,             # full mode: number of parallel jobs sharing the work
    [ValidateSet("dataset", "model")]
    [string]$LabelSource = "dataset"  # lora mode: which labels to fine-tune on
)

foreach ($v in "Gaspar", "Uid", "Gid") {
    if (-not (Get-Variable $v -ValueOnly)) {
        throw "Set -$v (or fill it in at the top of rcp\submit.ps1)."
    }
}
if (-not (Get-Command runai -ErrorAction SilentlyContinue)) {
    throw "runai is not on your PATH: install the Run:ai CLI first (see the setup steps)."
}

$rcpHome = "/home/$Gaspar"
$dir = "$rcpHome/$ProjectDir"
$count = if ($Mode -eq "full") { [Math]::Max(1, $Workers) } else { 1 }
$stamp = Get-Date -Format "MMdd-HHmm"
# The job command must contain no quotes, backslashes or pipes: the runai CLI re-splits it.
# Settings travel as environment variables; run_labeling.sh writes its own log file.
for ($w = 0; $w -lt $count; $w++) {
    $name = "querylm-$Mode-$stamp"
    if ($Mode -eq "lora") { $name = "querylm-lora-$LabelSource-$stamp" }
    if ($count -gt 1) { $name += "-w$w" }
    $runaiArgs = @(
        "submit", "--name", $name,
        "--image", $Image,
        "--gpu", $Gpu,
        "--run-as-uid", $Uid, "--run-as-gid", $Gid,
        "--environment", "HOME=$rcpHome",
        "--environment", "CONTACT_EMAIL=$Email",
        "--environment", "PROJECT_DIR=$dir",
        "--environment", "LOG_FILE=$dir/logs/$name.log",
        "--environment", "NUM_WORKERS=$count",
        "--environment", "WORKER_ID=$w",
        "--environment", "LABEL_SOURCE=$LabelSource",
        "--existing-pvc", "claimname=home,path=$rcpHome"
    )
    # short checks are interactive (guaranteed GPU, max 12 h); long runs are training jobs (may use spare GPUs
    # beyond the quota, can be preempted, and resume from their checkpoints)
    $interactive = @("selfcheck", "pilot", "merge") -contains $Mode
    if ($interactive) {
        $runaiArgs += "--interactive"
    }
    # interactive jobs would otherwise land on V100s; "default" is the A100-80G pool
    $pool = if ($NodePool) { $NodePool } elseif ($interactive) { "default" } else { "" }
    if ($pool) {
        $runaiArgs += @("--node-pools", $pool)
    }
    $runaiArgs += @("--command", "--", "/bin/bash", "$dir/rcp/run_labeling.sh", $Mode)

    Write-Host "runai $($runaiArgs -join ' ')`n"
    & runai @runaiArgs
    if ($LASTEXITCODE -eq 0) {
        Write-Host "`nSubmitted $name. Follow it with:  runai logs $name --follow`n"
    }
}
