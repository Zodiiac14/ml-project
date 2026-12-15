# QueryLM on EPFL RCP from WSL

Use Bash at the root of the integrated checkout. The workflow uses your Run:ai v1 login, SSH, rsync and your own home PVC. It needs no GitHub connection. Local validation covered mocked jobs and the installed CLI's help. The actual cluster, mount, image, CUDA, outbound package access and model download remain unverified.

## 1. Set up once

Use your EPFL GASPAR username. Run `runai login` if your session has expired. The following reads your numeric IDs over SSH and creates a private local Bash configuration with a new release ID. Review it before deployment. It contains no passwords or tokens. Only source a configuration you control.

```bash
read -rp 'EPFL GASPAR username > ' gaspar
bash rcp/rcp.sh init "$gaspar"
cat "${QUERYLM_CONFIG:-$PWD/.rcp/querylm.conf}"
bash rcp/rcp.sh --dry-run deploy
bash rcp/rcp.sh --dry-run batch
```

If SSH is unavailable during setup, create `.rcp/` and copy `rcp/config.example` to `.rcp/querylm.conf` and fill in GASPAR, RCP_UID, RCP_GID and a fresh VERSION manually. For offline checks without an account, run `bash tests/test_rcp.sh`. Dry runs print commands without contacting either service or reserving jobs. With no configuration they use a dummy identity. You can run `bash rcp/rcp.sh --dry-run deploy` before setup.

Defaults target project `course-cs-433-bradic`, pool `a100-40g`, image `nvcr.io/nvidia/pytorch:25.05-py3` and a single GPU, four CPUs and 24G host memory **per job**. The configuration also sets training parameters, the fixed model revision, storage and result paths. The estimator uses seed 17, penalty 0.05, budget 0.5 and abstention reward 0.15. LoRA uses seed 0. Check storage quota for the model cache, dependencies, hidden states and checkpoints.

## 2. Verify, deploy and run the smoke test

These commands access RCP. Run the block only when ready to copy the selected files and request one GPU.

```bash
bash rcp/rcp.sh check &&
bash rcp/rcp.sh deploy &&
bash rcp/rcp.sh submit smoke
bash rcp/rcp.sh status
bash rcp/rcp.sh logs smoke
```

The check verifies the local deployment inputs and tools, SSH identity, remote home, rsync and Run:ai project access. Deployment creates a private, exclusive `~/querylm-runs/$VERSION` on RCP. Only the job entry point, GPU requirements, named Python sources, split JSONL files and existing evaluation JSON/JSONL files go up. The configuration, credentials, Git metadata, virtual environments, caches and checkpoints stay out. A partial upload cannot be submitted. Use a new release after a failed transfer or change of code or settings.

**Read the smoke log before proceeding.** Expect a CUDA device, package versions, training steps with finite loss, a verified checkpoint, a positive count of gradable validation samples, `SUCCESS smoke` and exit code 0. The interactive job runs one epoch on at most 32 training examples, checks at most 16 validation examples, and imports the downstream CLIs. It requires access to PyPI and the pinned Hugging Face model unless cached. If logs are delayed while the pod starts, check status and retry. After completion you can also collect the persistent log as below. Resolve any failure before full submission.

## 3. Submit overnight jobs after verification

```bash
bash rcp/rcp.sh batch --smoke-verified
bash rcp/rcp.sh status
```

The flag records your manual confirmation in the command. Full submissions also check for a successful smoke marker in this release. The default batch schedules two independent jobs. After submission returns successfully the laptop can disconnect. Every dependent stage runs sequentially inside its own job.

| Mode | What it runs |
| --- | --- |
| `combined` | Combined LoRA with decision weight 10, validation, held-out test evaluation and paired form tests |
| `hidden` | Decision-prompt hidden states followed by offline estimator training and evaluation with the saved outcomes |
| `ablation` | Optional combined LoRA with decision weight 1 and the same validation and test evaluation |

Use the ablation only to study decision-loss weighting. To run one job instead of the batch, choose one line. A custom batch can list modes before the verification flag.

```bash
bash rcp/rcp.sh submit combined --smoke-verified
bash rcp/rcp.sh submit hidden --smoke-verified
bash rcp/rcp.sh submit ablation --smoke-verified
```

## 4. Monitor and collect

```bash
bash rcp/rcp.sh status
bash rcp/rcp.sh logs combined
bash rcp/rcp.sh logs hidden
bash rcp/rcp.sh collect
```

Log streams can be interrupted with Ctrl-C. Each job appends to `outputs/MODE/job.log` and writes `DONE` only after every stage succeeds. Collection makes a fresh folder under `.rcp/results` and prints its name. It skips binary weights, checkpoints, NumPy arrays and temporary files. The full files remain in your release on the PVC. Inspect `combined/eval_val.json`, `combined/eval_test.json`, `combined/paired.json` and `hidden/results/`. Results collected while a job is running may be incomplete.

## Recovery

Run:ai restarts use the same entry point and output path. Combined training automatically resumes from the saved optimizer checkpoint when present. Subsequent evaluation can run again. The hidden job invokes both stages again. Jobs already marked DONE skip execution. Each job name is reserved once on the PVC. A file lock inside the container guards the mode's output directory.

If submission failed after reservation or a job terminated, check status and logs first. Confirm that the old job is no longer running, pending or restarting. For a failed combined job, use a fresh recovery number from 1 through 999.

```bash
bash rcp/rcp.sh recover combined 1 --smoke-verified
bash rcp/rcp.sh logs combined 1
```

For the smoke job use `bash rcp/rcp.sh recover smoke 1` and `bash rcp/rcp.sh logs smoke 1`. Recovery reuses the existing release and can start from scratch if no checkpoint was written. For a partially submitted batch check which jobs were accepted and submit only the missing mode. If any deployment settings change, create a new release and repeat the smoke test. To retain an old configuration, set a new path **before** repeating step 1 and use that path in every later shell.

```bash
export QUERYLM_CONFIG="$PWD/.rcp/querylm-$(date -u +%Y%m%d-%H%M%S).conf"
```
