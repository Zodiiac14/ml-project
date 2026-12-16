# QueryLM handover after the RCP runs

**The smoke test, combined LoRA, hidden-state estimation and decision-weight ablation all completed successfully.** The downloaded collection is `.rcp/results/20261215-175457-24406-W5VlOB3E/`. No GPU work is pending for this report. Do not rerun the deployment workflow to reproduce the analysis.

Start with [FINAL_RESULTS.md](FINAL_RESULTS.md). It supersedes the pre-GPU status in [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) and the earlier session log. [EXPERIMENTS.md](EXPERIMENTS.md) and [LORA.md](LORA.md) describe the original protocol.

## What to put in the paper

- Use [the matched-budget figure](results/final/budgets.png) and [paired intervals](results/final/paired.png). At 50% search, combined ×10 achieved 22.70% with its own answers. With shared answers its advantage over model LoRA was just 0.10 percentage points. Keep the two comparisons separate.
- At 25% search, hidden MLP beat the model router by 2.00 points on shared answers. The advantage shrank to 0.75–0.80 points under [fixed dataset allocations](results/final/within_source.csv). Include the hidden logistic comparison and avoid selecting whichever head won on test.
- Include [the calibration check](results/final/calibration.png) and [the form test](results/final/robustness.png). Combined search on factual questions fell from 68.33% to 19.00% with conversational wrappers. There are no new grades for these rewrites.
- Use [the frontier](results/final/frontier.png) descriptively. The [training figure](results/final/training.png), ablation, cost and abstention tables are useful appendix material. Include the loss of overall correctness when abstaining.

## Reproduce without network or GPU access

From the local integrated checkout with the existing CPU environment and downloaded collection, run

```bash
cd /home/zodiac/projects/ml-project
mkdir -p .local-checks
export TMPDIR="$PWD/.local-checks" MPLCONFIGDIR="$PWD/.local-checks/mpl" OMP_NUM_THREADS=1
bash tests/local.sh
.venv/bin/python -m retrieval.final \
  --collection .rcp/results/20261215-175457-24406-W5VlOB3E \
  --output .local-checks/reproduced
diff -rq results/final .local-checks/reproduced
```

The last local verification passed 28 Python tests and mocked shell checks. The analysis validates the logs, seven adapter evaluations and selected predictions, reconstructs feature-only logistic regression on CPU, and emits [audit data](results/final/audit.json), CSV tables and PNG figures. It never loads QueryLM or contacts RCP. Byte comparisons depend on the same numerical libraries, fonts and plotting environment. To regenerate the canonical copy after review, omit the output argument.

The raw collection is private and ignored by Git. A checkout without that directory can read all consolidated findings but cannot independently rebuild them. The collector excluded binary checkpoints and hidden arrays. Preserve the downloaded folder and the original project inputs. Do not commit personal configuration, remote logs, raw outputs or model weights.

## Remaining work

1. Have a teammate check the narrative against [the adapter table](results/final/adapters.csv), [the shared quotas](results/final/matched_shared.csv), [the adapter quotas](results/final/matched_own.csv) and [paired comparisons](results/final/paired.csv). Report nominal intervals and the exploratory multiplicity correction. Preserve the AI-assistance disclosure in the final submission.
2. Use strict `p > 0.5` for archived defaults. Label the inclusive legacy curve separately. If maintaining the evaluation code later, unify these conventions and add a tie regression test. Preserve the original evaluation files.
3. Flag the difference of one original search between the paired run and standard combined evaluation. The aggregate paired export cannot identify which item changed. Any future collection should include paired IDs, scores for both formats and test predictions from both estimator architectures.
4. Treat fresh holdout confirmation, multiple seeds, unseen styles, live query generation and timing as future research requiring separate authorization. No new jobs are required to finish the current analysis.
