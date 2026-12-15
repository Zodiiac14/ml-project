# Study design and reproduction

The question is whether predicting both potential answers' correctness helps choose when to retrieve. The offline unit is one question with a stored pair of outcomes. No new Wikipedia calls or LLM generations enter the CPU accuracy estimates.

## Reproduce from the repository root

The existing Python 3.12 virtual environment has the CPU dependencies. For a fresh environment install a compatible CPU PyTorch build and `requirements.txt`. Use the following commands to write a separate local copy.

```bash
mkdir -p .local-checks
export TMPDIR="$PWD/.local-checks" MPLCONFIGDIR="$PWD/.local-checks/mpl"
bash tests/local.sh
.venv/bin/python -m retrieval.run --output .local-checks/offline
.venv/bin/python -m retrieval.robust --output .local-checks/paired.json
```

The archived [results](results/offline/results.json) contain configuration, counts, split-specific selection statistics, validation loss histories, calibration bins, probability diagnostics, action metrics by source, cost sweeps, matched quotas, paired intervals and risk curves. [Predictions](results/offline/predictions.jsonl) have one ID and two calibrated probabilities per test question. The output path is part of the configuration. Model files include weights, preprocessing and temperatures and are ignored by Git. Use a new output directory for each changed configuration.

```bash
.venv/bin/python -m retrieval.run --output .local-checks/alternate \
  --seed 17 --budget 0.25 --penalty 0.10 --abstain 0.20 --penalties 0 0.05 0.10 0.20
```

The second command illustrates a sensitivity analysis. The published results use the defaults. The reported test set has now been examined. Future exploratory changes should be selected on validation and confirmed on fresh data.

## Data and feature timing

The labeling model is Kausp11/querylm-dclm-1.4b at revision `02b81e48f11cc84ab7f38829c700487aec621f79`. The original collection sampled six sources and deduplicated normalized prompts. We check for repeated IDs and normalized questions, missing joins, source and grading mismatches, incorrect stored question prefixes and incomplete binary outcomes. The full prompt is rebuilt with the original formatting routine because the displayed label question stops at 500 characters. Correctness is the repository's accepted-answer match or GSM8K last-number match. There are 500 test questions from each of PopQA, NQ-Open, TriviaQA and GSM8K. Dolly and SmolTalk have no paired binary grades and are excluded from these analyses.

| Split | Both fail | Retrieval fixes | Retrieval hurts | Both correct | Total |
|---|---:|---:|---:|---:|---:|
| Train | 11,874 | 2,073 | 478 | 1,575 | 16,000 |
| Validation | 1,479 | 261 | 50 | 210 | 2,000 |
| Test | 1,498 | 254 | 59 | 189 | 2,000 |

- **Before answering** we use next-token entropy, log probability of the answer cue, log probability of the web cue and the top-two probability margin at the few-shot decision position. Probabilities are floored at 1e-30 before logs. The top five probabilities in the archive were rounded. Question features are log one plus words and characters, counts of digits, capitals and punctuation and a wh-word indicator. There are no source IDs, references, correctness flags, reference losses, generated answers or retrieved text in this input. Formatting and length may still reveal the dataset indirectly.
- **Confidence baselines** search at high entropy, high answer cue surprisal, small margin or high web probability. A separate first-answer-token entropy score needs an extra forward pass with the answer cue. Draft surprisal is the negative mean log probability of a generated direct answer. Neither additional signal enters pre-answer estimators. Counting only retrievals omits their additional inference costs.
- **Optional hidden features** come from the final block at the last decision-prompt token. The existing hook and length batching restore input order. Only the four gradable sources are encoded. Each completed split is saved atomically and reused after ID, prompt digest, revision, shape and finiteness checks. The estimator appends the vectors and reruns the same study. Never substitute a bare array with unknown order.

## Estimation and selection

The labels are the two observed correctness bits, including all ties. Each head estimates a marginal probability. Their difference estimates expected net correctness gain, without requiring independent outcomes. The linear model has two independent logistic heads. The MLP uses one shared 32-unit ReLU layer and two logits. Both minimize mean binary cross-entropy with logits, using training-only means and population standard deviations (floor 1e-5). CPU training uses seed 17, one PyTorch thread, random permutations, batches of 512, AdamW weight decay 0.01 and 40 epochs. Learning rates are 0.025 for logistic regression and 0.005 for the MLP.

For each architecture we retain the lowest joint validation BCE epoch. Per head, choose the validation BCE minimizing logit temperature from 0.7, 0.8, 0.9, 0.95, 1, 1.05, 1.1, 1.2, 1.4, 1.6 and 2. Select the architecture by calibrated joint validation BCE. The same validation set serves several choices, which can make validation estimates optimistic. No optimizer step uses validation or test outcomes. Report test BCE in nats (probabilities clipped at 1e-12 and 1 minus 1e-12), Brier score, tie-aware AUROC and count-weighted absolute calibration error over ten equal-width bins. Raw diagnostics accompany calibrated diagnostics.

## Decisions and uncertainty

For each request the primary rule searches when `p1 - p0 > penalty`. Ties go direct. The default penalty of 0.05 is a scenario in correctness units per retrieval. Utility is mean correct minus penalty times retrieval rate. A separate validation rule maximizes empirical utility over distinct score cutoffs, preferring fewer searches at a tie. Its stored threshold uses an inclusive comparison. We use it for the confidence baselines and as a sensitivity analysis for both value estimators. The cost sweep also shows an upper budget constraint, taking only positive net gains up to the cap.

Matched comparisons rank a batch by score, use seeded random tie breaks and take exactly floor(budget times batch size). This can force unfavorable searches. The grid covers 0 to 100% in five-point steps, the requested budget and the archived LoRA operating rates. This is a batch allocation rule, with no tuning against test outcomes. Random uses a single seeded uniform ranking. The unconstrained oracle uses the observed gain and the exact-quota oracle ranks by it. Neither can be deployed. The LoRA rows are joined by ID, and archived accuracy and search frequency are checked against the saved summaries. For controlled comparisons we apply the LoRA probabilities to the same few-shot answer pairs as every other router. The fixed LoRA operating rule is strictly above 0.5.

Wilson 95% intervals describe marginal overall accuracy. Paired percentile intervals resample 2,000 sets of test questions with replacement while holding the fitted policies and assigned actions fixed. These intervals omit training variation, dataset shift, clustering, randomness in the retrieval service and multiple comparisons.

The abstention policy takes the largest of `p0`, `p1 - penalty` and the abstention payoff (default 0.15), favoring answering on ties. A separate cutoff maximizes realized validation utility at the same payoff, searching a grid of one-percent validation quantiles of the better answer value plus the analytic and endpoint choices. Abstentions earn the payoff in utility and zero in overall correctness. Coverage is the fraction answered, including retrieved answers. Selective accuracy uses answered rows only and is undefined at zero coverage. Risk is one minus selective accuracy. Search and abstention rates use all questions.

## Training and form interventions

[Combined supervision](LORA.md) gives each decision at most one target and retains generation tokens on masked rows. [The GPU instructions](RUN_RCP.md) detail the final-epoch comparison and the optional decision weight ablation. Adapter evaluation conditions on the old queries and passages, so it cannot measure how the new model's own queries would perform.

[Paired results](results/paired.json) use a separate logistic estimator trained identically on only the six question features. The archived neural features cannot be reused for edited text. Each test question is paired with its deterministic `form_test.chat` wrapper. The same intervention and a template rewrite to “Calculate …” are applied to 500 generated arithmetic questions (seed 0). The CPU comparison uses strict gain above 0.05. GPU comparison uses the loaded adapter's probability above 0.5. Report paired direction counts and total flips. Rewritten prompts have no new outcome labels. They are evaluation only. Optional chat augmentation acts on training IDs alone.

## Optional live pilot

`retrieval.multistep` is an inference heuristic. A single trajectory records a one-lookup prefix and a two-lookup result. It keeps the highest mean log-probability draft, stops at -0.5, declines below -1.5, searches a shortened question first, then appends a candidate answer to refine the query. These are illustrative uncalibrated thresholds. A failed attempt counts, a duplicate stops, and a 1,024-token limit reserves generation space. Each Wikipedia lookup may entail multiple HTTP requests. The original automatic fallback is bypassed. Timings are cumulative wall time from the same trajectory, excluding model loading. Use them only for within-trajectory comparisons.

This pilot is excluded from the RCP batch and deployment payload. Only on a separately authorized GPU checkout with the dependencies installed and permission to send validation queries to Wikipedia, the explicit invocation is

```bash
.venv/bin/python -m retrieval.multistep --live --limit 20 \
  --user-agent "QueryLM research ($CONTACT_EMAIL)" --output .local-checks/live.json
```

Use a genuine contact address. The pilot grades the first 20 short-answer validation rows. No recorded single-step outcomes can substitute for live second retrievals.
