# Local Git handover

Base `b9d4f1f` remains on `main` and the starting `feature/cost-aware-retrieval`. The assembled work is on `integration/extended-project`. Use `git log --graph --oneline integration/extended-project` to inspect history. All hashes are local. No pushes or changes to remote configuration are required.

| Local branch | Contribution | Parent or prerequisite |
|---|---|---|
| feature/shared-infrastructure | `47dc06d` aligned splits, features, dependencies | base |
| experiment/confidence | `c826a32` confidence scores, metrics and audit | shared |
| experiment/value-estimator | `a29acf5` two BCE estimators and calibration | confidence in history, only shared needed for independent use |
| experiment/cost-aware | `07f6182` utility and budget comparisons | value and confidence |
| experiment/abstention | `1696493` selective decisions, study CLI, figures, CPU results | cost-aware |
| experiment/hidden | `fa1ecbd` final-block extraction and alignment | abstention in history, shared for extraction |
| experiment/robustness | `1906900` paired CPU and adapter decisions | shared, value and cost |
| experiment/combined-lora | `b3f63b8` combined training, augmentation, tests and recovery | base |
| feature/rcp | `55129aa` Bash orchestration and tests | base in history, full payload requires combined and robustness stack |
| experiment/multi-step | `00eb29f` optional two-lookup pilot | integration checkpoint `6884137`, shared for standalone use |

Integration merged LoRA at `8abc34f` and RCP at `94791f0`. It then fast-forwarded through the optional pilot. Include `80b6d62` for the workspace-local RCP defaults, centralized utility settings, dry-run preview and end-to-end tests. `339dd38` adds the results report, methodology and the pilot grading fixture. The last handover-only commit is identified by `git rev-parse integration/extended-project`.

## Reusing selected changes locally

Start from a clean tree. Keep main untouched. The following examples are independent options for a future integrator.

- For the original LoRA pipeline plus combined supervision, create a fresh local branch from `b9d4f1f` and cherry-pick `b3f63b8`. Its tests use NumPy and PyTorch. See LORA.md.
- For the offline study alone, create a new local branch at `1696493`. The default CLI works without hidden arrays. Use `1906900` instead to include both hidden and paired extensions.
- For just the estimator, start from `47dc06d` and restore the two files `retrieval/value.py` and `tests/test_value.py` from `a29acf5` on the new branch. This avoids bringing in unrelated progress history. For the optional pilot, the corresponding files are `retrieval/multistep.py` and `tests/test_multistep.py` at `339dd38`.
- For the complete deployment workflow, use the integrated branch. The standalone controller branch does not contain the other branches' Python modules. If porting, take `rcp/rcp.sh`, `rcp/job.sh`, `rcp/config.example`, `RUN_RCP.md`, `tests/test_rcp.sh`, `.gitignore` and `requirements-gpu.txt` from integration along with the CPU and LoRA code. Verify the dry-run manifest first.

Earlier isolated worktrees hold the LoRA and RCP branches. Their commits are already in the integrated history. No checkout of those worktrees is necessary. Always preserve original artifacts and avoid destructive commands.
