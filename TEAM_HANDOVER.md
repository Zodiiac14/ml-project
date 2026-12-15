# Continuing the QueryLM experiments

Open the local `integration/extended-project` checkout. The [report](IMPLEMENTATION_REPORT.md) summarizes the experiment and [methods](EXPERIMENTS.md) explain the numbers. The original data, labels and adapter evaluations remain in place. No remote deployment, submission or GitHub changes have occurred.

## Local verification

```bash
cd /home/zodiac/projects/ml-project
git status --short --branch
bash tests/local.sh
bash rcp/rcp.sh --dry-run deploy
bash rcp/rcp.sh --dry-run batch
```

The expected outcome is 25 Python tests and a separate shell pass. Logs from the shell harness describe simulated jobs. Dry runs can use a dummy identity. The saved CPU study is in `results/offline/` with the paired control in `results/paired.json`. To change settings, use a new output directory as shown in EXPERIMENTS.md.

## When the account owner is ready

Follow [RUN_RCP.md](RUN_RCP.md) from setup through smoke. Only the account owner should run the remote commands. Review the identity, project, pool, quota, storage and release version first. No earlier personal GPU run has been verified. Confirm the smoke log shows CUDA, nonzero first gradient, finite loss, a readable checkpoint, graded validation rows, SUCCESS smoke and exit code zero. Only then use the documented verified batch.

The default pair of one-GPU jobs can run independently after submission. Use the third job only for the explicit decision-weight comparison. The optional Wikipedia pilot is separate from all of these. If preempted, check job status before manual recovery. Keep the same configuration and version for checkpoint recovery.

## Reviewing a collection

1. Confirm each mode has a DONE marker and inspect its job log. Check the revision and compare optimizer steps, usable training rows, unmasked labels and validation metrics. Retain final-epoch evaluation conditions.
2. Compare combined `eval_test.json` with the archived end-to-end summaries. Use `base_outcomes_with_adapter_decisions` for the controlled comparison. Keep the 490-label factual AUROC separate from AUROC across all sources. Check the new paired adapter decisions in `combined/paired.json`.
3. Compare `hidden/results/results.json` with the CPU-only feature run at the same penalty and quota. Check calibration per head and report sample counts. Synthetic tests are excluded from scientific results.
4. If the ablation ran, report both weights and training budgets. Avoid picking the best test run retrospectively. Treat any new hypothesis as exploratory until evaluated on fresh data.
5. Keep results private and local. Preserve this project's AI-assistance disclosure when preparing course materials.
