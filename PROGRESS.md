# Session progress

## After RCP collection

The account owner completed the smoke test and all three GPU experiments. The local analysis of collection `20261215-175457-24406-W5VlOB3E` verified the four job logs, seven adapter evaluations and selected estimator predictions. No additional jobs or remote actions were taken during the analysis. The [final findings](FINAL_RESULTS.md), six figures and consolidated tables under `results/final/` are ready. All 28 Python tests and mocked orchestration passed. Use [TEAM_HANDOVER.md](TEAM_HANDOVER.md) for local reproduction and paper review.

A second local reproduction matched all 21 CSV tables, six figures and audit JSON byte for byte. Report links and headline tables were checked against the generated outputs. Git metadata is read-only under the current sandbox. The new analysis, results and handover are in the working tree, uncommitted. The private collection stays ignored.

## Earlier state before RCP execution

Implementation and offline validation complete on `integration/extended-project`. All experiment contributions are committed. Start with [TEAM_HANDOVER.md](TEAM_HANDOVER.md), [GIT_HANDOVER.md](GIT_HANDOVER.md) and [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md).

Run `bash tests/local.sh` and `bash rcp/rcp.sh --dry-run deploy` from this repository. CPU results, plots and predictions are tracked under `results/`. Keep further project filesystem work inside this checkout. Earlier isolated worktrees have been integrated and left untouched. No credentials are needed for offline work. No GitHub push, remote repository edits, SSH connections to RCP, transfers or job submissions were made.

Pending external verification is the account owner's GPU smoke run. See RUN_RCP.md. No unattended remote work is authorized. Only after human verification can the two default jobs run. The optional ablation and live pilot remain unexecuted.

## Development log in chronological order

All changes are local. Base is b9d4f1f, also the untouched main. No remote operations authorized.
Run commands at repository root with .venv/bin/python. Follow IMPLEMENT.md and keep existing artifacts intact.

- Inspected the original scripts, results and RCP workflow. NumPy and Matplotlib installed in existing CPU venv.
- In progress on feature/shared-infrastructure. Validate IDs and build paired, gradable splits. Next, stack confidence, value, cost, abstention and robustness branches. Reserve test scoring until selection is fixed.
- Independent worktrees /tmp/querylm-combined and /tmp/querylm-rcp start at base for experiment/combined-lora and feature/rcp. Integrate after testing. GPU access, transfer and job submission remain outside this session.

- Shared data checks pass for 30,000 IDs. Train/validation/test retain 16,000/2,000/2,000 questions with two graded answers. Three data and two confidence tests passed.
- Recomputed archived accuracy/search and factual AUROC from per-question files. Dataset 0.246/0.749/0.5880, model 0.2165/0.604/0.8221 (490 factual labels). Confidence selection code ready. Next implement BCE and calibration.
- Both BCE models trained locally, seed 17. Calibrated validation BCE 0.418295 logistic (epoch 23), 0.405801 MLP (epoch 38). Two value tests passed. Next budget matching and abstention.
- Cost policy implements strict delta, validation cutoff, capped requests and matched quotas with paired bootstrap. Two tests passed. Next selective prediction and full study.
- Ran full fixed-evidence CPU evaluation and inspected figures. All 11 current tests passed. MLP accuracy 21.75% at 75% search (lambda 0.05), 20.40% at 50% budget. Selective 35.14% at 52.65% coverage, 18.50% overall. Outputs under results/offline. Next implement hidden-state extraction and paired form checks, then integrate LoRA and deployment.
- Hidden-state extraction is pinned to labeling revision and final block. Mock passed sorting, resume and ID/prompt mismatch checks. GPU run pending.
- CPU text-only paired robustness ablation ran. Chat flipped 108/1500 factual, 19/500 GSM8K and 257/500 arithmetic decisions. GPU adapter comparison wired separately. Next merge and verify local workflows.
- Integrated b3f63b8 and 55129aa. Passed 18 Python tests, syntax, mocked RCP orchestration, integrated dry runs and all GPU module help commands. Offline run repeated with no tracked differences. No external access to RCP. Next optional bounded search and final handover.
- Optional G is local code only. Three mocked tests passed for bounded lookup, duplicate/failure stopping, abstention and prompt size. No live requests. All further checks use TMPDIR and MPLCONFIGDIR under .local-checks/ in this checkout.
- Passed independent replay of exported predictions, matched quotas and a full CLI run using synthetic hidden columns (fixture only). Local suite now has 24 Python tests. RCP defaults use ignored .rcp/ for local config and collection, and dry runs work without SSH setup. Added centralized estimator settings and reran shell mocks.
- Final suite passed 25 Python tests, including mock paired multi-step grading, plus Bash syntax and offline orchestration. Results and methods documented. Remote execution, live retrieval and real GPU feature extraction remain unverified.
