# Learning When to Search: LoRA Routing for a Small Search-Augmented Language Model

**EPFL Machine Learning (CS-433) — ML4Science, Fall 2026**  
Pavle Bradic · Nikola Zivic · Mihailo Nesic

## Overview

A search-augmented language model should not retrieve information for every question. Retrieval can correct factual errors, but adds external calls and can also introduce incorrect evidence. We study whether a small language model can learn when to search, balancing answer accuracy against retrieval frequency.

We fine-tune the 1.4B-parameter [QueryLM](https://huggingface.co/Kausp11/querylm-dclm-1.4b) using LoRA and compare dataset-derived, model-derived and combined supervision. The first generated token after a question determines the route: `<WEB_QUERY>` requests retrieval and `Answer` answers directly. The default policy searches when the normalized probability of the search token exceeds 0.5. Equal-budget comparisons rank questions by the router score and allocate a fixed number of searches.

The primary evaluation uses stored Wikipedia passages, not live retrieval. Search frequency is a proxy for retrieval cost; we do not report measured latency, energy or compute savings.

## Data and supervision

We sample 30,000 questions from six datasets, with 4,000 training, 500 validation and 500 test examples per source. The archived data splits and model-generated labels are included in the repository.

| Source | Type | Role |
|---|---|---|
| [PopQA](https://huggingface.co/datasets/akariasai/PopQA) | Factual QA | World knowledge |
| [NQ-Open](https://huggingface.co/datasets/google-research-datasets/nq_open) | Factual QA | World knowledge |
| [TriviaQA](https://huggingface.co/datasets/mandarjoshi/trivia_qa) | Factual QA | World knowledge |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | Arithmetic | Self-contained reasoning |
| [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | Instructions | Self-contained tasks, excluding general/open QA |
| [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) | Conversation, summarization and rewriting | Self-contained tasks |

The original model answers each question twice: directly and using a passage retrieved from Wikipedia. Short answers are graded by normalized accepted-answer matching; GSM8K uses the last number. For factual examples, label 1 means retrieval fixes a wrong answer; label 0 means the answer was known or retrieval harmed it. Both-wrong factual questions have no decision label. Long-form Dolly/SmolTalk examples use a likelihood-improvement proxy rather than binary answer accuracy. The four gradable datasets yield 16,000 training, 2,000 validation and 2,000 test examples for the controlled routing analyses.

| Adapter | Decision target | Query/answer supervision |
|---|---|---|
| Dataset LoRA | Dataset origin | Dataset route |
| Model LoRA | Model-derived label | Model-label route; missing decisions skipped, search examples oversampled |
| Combined LoRA | Model-derived label | Dataset route; missing decisions masked, generation retained |
| Combined LoRA ablation | Same as combined, decision weight 1 | Same as combined |

The shared training configuration uses rank 16, alpha 32, all 144 linear layers in the 24 transformer blocks, learning rate 2e-4, two epochs, 4,096-token micro-batches and four accumulation steps. The base model remains frozen. The default decision weight is 10; the ablation uses 1. Training uses seed 0. See [LORA.md](LORA.md) for the loss masks, training differences and recovery procedure.

## Main results

### End-to-end accuracy and retrieval rate

Each adapter uses its own generated answers. All percentages below are computed on the same 2,000 gradable test questions. Defaults use a strict search-score threshold greater than 0.5.

| Method | Never search | Always search | Default accuracy | Default search rate | Factual AUROC |
|---|---:|---:|---:|---:|---:|
| Original QueryLM (two-shot) | 12.40% | 22.15% | 12.40% | 0.00% | 0.520* |
| Dataset LoRA | 13.40% | 24.75% | 24.60% | 74.90% | 0.588 |
| Model LoRA | 12.15% | 22.15% | 21.65% | 60.40% | 0.822 |
| Combined LoRA (weight 1) | 13.60% | 25.20% | 22.30% | 47.30% | 0.804 |
| Combined LoRA (weight 10) | 13.45% | 25.35% | 22.75% | 51.20% | 0.830 |

\* Original-model AUROC uses the two-shot search-vs-answer log-probability difference, even though the default router does not search.

The combined weight-10 adapter improves default accuracy by 1.10 percentage points over the model-label adapter while reducing search frequency by 9.20 points (paired 95% accuracy-difference interval: -0.05 to +2.25 points). The dataset-label adapter still achieves the highest default accuracy, at a higher search rate.

### Accuracy at equal search budgets

The first comparison allows each adapter to use its own generated answers; the second replays every router's decisions on the original model's identical stored answers, isolating routing from generation quality.

![Matched-budget accuracy with own and shared answer outcomes](results/final/budgets.png)

| Method | Own answers, 50% search | Shared answers, 50% search |
|---|---:|---:|
| Original search-token confidence | 17.65% | 17.65% |
| Original answer-token entropy | — | 20.70% |
| Dataset LoRA | 20.95% | 19.35% |
| Model LoRA | 20.90% | 21.20% |
| Combined LoRA (weight 1) | 22.50% | 21.40% |
| Combined LoRA (weight 10) | 22.70% | 21.30% |

At 50% retrieval, combined weight 10 exceeds both original adapters using its own answers (nominal paired intervals exclude zero; the contrasts do not survive the broad multiple-comparison adjustment). On shared answers, its advantage over model LoRA is only 0.10 percentage points, with a confidence interval crossing zero. This indicates that much of the improvement is in answer generation conditioned on evidence, not unambiguously better routing.

The figure above is the archived matched-budget figure. The original search-confidence curve added in the follow-up analysis is available in [budget_shared_answers.csv](results/followup/budget_shared_answers.csv), along with a 200-ranking random baseline and the hindsight oracle. The original single-seed random results in the archived figure may differ slightly from this averaged baseline.

### AUROC by factual dataset

AUROC is evaluated against explicit model-derived labels on the 490 labelled factual test questions (131 PopQA, 86 NQ-Open, 273 TriviaQA). The other 1,010 factual test questions were incorrect both ways and excluded from this metric.

| Router / score | PopQA | NQ-Open | TriviaQA | All factual |
|---|---:|---:|---:|---:|
| Original search confidence | 0.5421 | 0.4517 | 0.5312 | 0.5199 |
| First answer token entropy | 0.8768 | 0.7327 | 0.8052 | 0.8114 |
| Dataset LoRA | 0.6911 | 0.6408 | 0.5212 | 0.5880 |
| Model LoRA | 0.8691 | 0.8243 | 0.7967 | 0.8221 |
| Combined LoRA (weight 1) | 0.8803 | 0.7840 | 0.7674 | 0.8041 |
| Combined LoRA (weight 10) | 0.8796 | 0.8271 | 0.8035 | 0.8297 |

The original search-token confidence score is weak; answer-token entropy is stronger but requires an extra inference pass. The combined weight-10 model gives the highest observed overall factual AUROC, although the difference from model LoRA is statistically uncertain. See [per-dataset AUROC and bootstrap intervals](results/followup/auroc_per_dataset.csv) and [paired AUROC differences](results/final/auc_diffs.csv).

### Robustness to question form

Conversational wrappers reduced the combined adapter's factual search rate from 68.33% to 19.00%, with 794 of 1,500 decisions flipping (767 from search to direct). This is a substantial limitation: the router is sensitive to style, not only to knowledge need. The rewritten questions were not independently regraded, so this test establishes a change in retrieval behavior rather than a measured accuracy loss.

## Additional exploratory experiments

The repository also includes feature-only logistic regression and MLP retrieval-value estimators and versions using the model's 2,048-dimensional decision-position hidden state. The estimators predict direct and retrieved correctness separately and rank by the estimated difference. Data preprocessing, fitting and model/threshold selection use the training/validation splits; performance is evaluated on the held-out test split.

At a 25% retrieval budget on identical original-model answers, the model-label LoRA achieves 16.95% accuracy, the feature MLP 18.00%, hidden logistic regression 18.90% and hidden MLP 18.95%. The hidden MLP advantage over model LoRA shrinks substantially when each dataset is assigned the same number of retrievals, so this is not evidence of a large improvement within every dataset.

Cost-sensitive routing, probability calibration and abstention are explored under assumed utility parameters rather than measured infrastructure cost. Abstention increases accuracy among attempted questions but reduces overall correctness at its selected coverage. A multi-step retrieval pilot is implemented but not experimentally validated; no completed multi-step results are claimed.

For the complete scientific analysis, including uncertainty, limitations and additional figures, see [FINAL_RESULTS.md](FINAL_RESULTS.md) and [EXPERIMENTS.md](EXPERIMENTS.md).

## Repository structure

| Path | Purpose |
|---|---|
| `collect_datasets.py` | Download, normalize, deduplicate and split source datasets |
| `label_with_model.py` | Generate direct/retrieved answers, labels, confidence features and optional hidden states |
| `finetune_lora.py` | LoRA training, checkpoint recovery and adapter evaluation |
| `form_test.py` | Original prompt-form evaluation |
| `analyze_results.py` | Original adapter analysis and figures |
| `followup_analysis.py` | Dataset-wise AUROC and original-model confidence baseline |
| `retrieval/` | Offline estimators, cost policies, calibration, robustness and consolidated analysis |
| `data/`, `labels/` | Committed question splits and labelled outcomes/features |
| `lora_dataset/`, `lora_model/` | Original adapter evaluation rows, summaries and training logs (not weights) |
| `results/final/`, `results/followup/` | Consolidated results, curves, intervals and audit records |
| `results/rcp/` | Archived RCP evaluation rows, summaries, logs and plots for CPU-only reproduction |
| `results/offline/` | Feature-only CPU experiment results and predictions |
| `rcp/` | EPFL RCP job automation, original PowerShell workflow and extended Bash workflow |
| `tests/` | Python unit tests and mocked orchestration checks |

## Reproducing the results

### 1. Clone the repository and set up a CPU environment

Use the exact final Git commit provided with the submission to avoid changes after evaluation. The submission commit includes the archived RCP evaluation outputs required to reproduce the reported analyses without retraining.

```bash
git clone https://github.com/Zodiiac14/ml-project.git
cd ml-project
# Optional: git checkout <final-submission-commit>
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Linux/WSL CPU PyTorch; use a platform-appropriate PyTorch build otherwise.
python -m pip install 'torch>=2.6' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The local development environment used Python 3.12. The CPU requirements specify PyTorch >=2.6, NumPy 1.26.4 and matplotlib 3.9.4. GPU jobs used the NVIDIA PyTorch 25.05 image, CUDA-enabled PyTorch, transformers 4.56.0 and A100-SXM4-40GB hardware. Install the GPU extras in an existing compatible CUDA/PyTorch environment if running outside RCP:

```bash
python -m pip install -r requirements-gpu.txt
```

### 2. CPU-only checks and reproductions from a fresh clone

There is no need for Run:ai, a GPU, an API key or a model download to inspect the stored results, test the offline code, or reproduce the following lightweight analyses.

```bash
bash tests/local.sh

# Original-model confidence + original dataset/model adapters only.
# Keep regenerated outputs separate from the committed reference CSVs.
python followup_analysis.py --out .local-checks/followup-original

# Feature-only logistic and MLP retrieval-value experiments.
python -m retrieval.run --output .local-checks/offline
```

The follow-up script automatically includes the two original adapter scores from their committed evaluation JSONL files. To reproduce all four adapters and the complete analysis from the archived RCP outputs, follow step 4. `tests/local.sh` uses the local virtual environment and runs Python unit tests, Bash syntax checks and mocked RCP orchestration, not real GPU jobs. The recorded implementation validation passed 28 Python tests and offline orchestration checks.

On macOS, the system Bash (3.2) cannot parse the RCP scripts and `flock` is not installed, so install newer tools with Homebrew before running the checks: `brew install bash flock`, then `PATH="$(brew --prefix)/bin:$PATH" bash tests/local.sh`. The Python unit tests alone run with `python -m unittest discover -v`.

The original analysis may also be regenerated by running `python analyze_results.py` in a disposable checkout; it writes into `figures/`. The optional original `form_test/` outputs must be regenerated to include the original full form comparison there.

### 3. Reproduce adapter training on a CUDA device

Model revision: `02b81e48f11cc84ab7f38829c700487aec621f79` of [Kausp11/querylm-dclm-1.4b](https://huggingface.co/Kausp11/querylm-dclm-1.4b). Use the committed `data/` and `labels/` to reproduce the training on the same questions and evidence. Downloading or relabelling the datasets is unnecessary for this route.

On a Linux CUDA machine with sufficient GPU memory and the GPU dependencies installed, run the following with fresh output directories. Each train invocation evaluates the held-out test split and saves adapter weights and evaluation rows. The archived runs used one A100-40GB per adapter; hardware, package and numerical differences can affect exact results.

```bash
REV=02b81e48f11cc84ab7f38829c700487aec621f79
mkdir -p .local-checks
python finetune_lora.py train --revision "$REV" --device cuda \
  --label-source dataset --out-dir .local-checks/lora_dataset
python finetune_lora.py train --revision "$REV" --device cuda \
  --label-source model --out-dir .local-checks/lora_model
python finetune_lora.py train --revision "$REV" --device cuda \
  --label-source combined --decision-weight 10 --out-dir .local-checks/combined
python finetune_lora.py train --revision "$REV" --device cuda \
  --label-source combined --decision-weight 1 --out-dir .local-checks/ablation
```

For the original adapter methodology, see the scripts' `--help` and [LORA.md](LORA.md). To reproduce the extended experiment workflow on EPFL RCP, follow [RUN_RCP.md](RUN_RCP.md): configure your own project/identity, deploy, complete a smoke test, submit the desired jobs (combined, ablation and hidden) and collect the output. The jobs evaluate on validation and test, with a separate robustness evaluation for combined weight 10. The original PowerShell workflow is in `rcp/submit.ps1` and `rcp/run_labeling.sh`. The RCP scripts use your own account, PVC and cluster access; credentials and personal configuration must not be committed.

For the optional hidden-state experiment on an appropriate CUDA machine:

```bash
python -m retrieval.hidden --revision "$REV" --output .local-checks/hidden
python -m retrieval.run --hidden .local-checks/hidden --output .local-checks/hidden-results
```

### 4. Reproduce the complete follow-up and consolidated results (CPU only)

The archived RCP collection is included in `results/rcp/20261215-175457-24406-W5VlOB3E/`. It contains the completed smoke, combined, ablation and hidden-state experiment outputs needed for the analysis. Run the following commands from the repository root in the CPU environment set up in step 1. No GPU, Run:ai connection, model download or retraining is required.

```bash
COLLECTION=results/rcp/20261215-175457-24406-W5VlOB3E
export OMP_NUM_THREADS=1 MPLBACKEND=Agg

# Consolidated results, paired statistics, budget curves and figures.
python -m retrieval.final --collection "$COLLECTION" \
  --output .local-checks/reproduced
diff -rq results/final .local-checks/reproduced

# Per-dataset AUROC and confidence routing baselines for all four adapters.
python followup_analysis.py \
  --router combined="$COLLECTION/combined/eval_test_rows.jsonl" \
  --router ablation="$COLLECTION/ablation/eval_test_rows.jsonl" \
  --out .local-checks/followup-reproduced
diff -rq results/followup .local-checks/followup-reproduced
```

Both directory comparisons returned no differences in our local verification. Other dependency versions or platforms may cause numerical or figure-rendering differences. 

An independent fresh-clone check on macOS (Apple Silicon, Python 3.13) passed the audit and reproduced the follow-up tables exactly. Four consolidated tables (`gain_bins.csv`, `paired.csv`, `probability_diffs.csv`, `ranking.csv`) differed by at most 1e-4, consistent with floating-point near-ties (for example, swapping one near-tied pair changes a factual AUROC by 1/(251·239) ≈ 1.7e-5); all other tables were identical and only the figure rendering differed.

The reference tables are [auroc_per_dataset.csv](results/followup/auroc_per_dataset.csv) and [budget_shared_answers.csv](results/followup/budget_shared_answers.csv), with additional statistical results under [results/final/](results/final/).

To analyse newly trained adapters instead of the archived runs, pass their evaluation JSONL paths to the follow-up script via the `--router` options. The complete consolidated audit expects a corresponding collected RCP release in the same directory structure, including logs, summaries and saved predictions (see [RUN_RCP.md](RUN_RCP.md)).

Model weights, multi-GB hidden-state arrays and private RCP configuration are intentionally omitted. The training and hidden-state extraction procedures in step 3 allow these to be regenerated. The archived evaluations allow the reported consolidated and follow-up analyses to be recalculated without regenerating those large artifacts.

### 5. Recreate the dataset and labels from scratch (optional)

The original dataset collection uses Hugging Face `datasets`, `pyarrow`, `huggingface_hub` and `transformers` in addition to the standard Python library. These collection-only dependency versions were not fully locked in the original repository. For a fresh collection install them in the environment, then use a distinct output path:

```bash
python -m pip install datasets pyarrow huggingface_hub transformers==4.56.0
python collect_datasets.py --per-source 5000 --seed 0 --out-dir .local-checks/new-data
```

To recreate labels on GPU, use `python label_with_model.py --help` and the original RCP labeling workflow (`rcp/submit.ps1` modes `selfcheck`, `pilot`, `full`, `merge`). The original run used Wikipedia, a descriptive User-Agent with contact information, three workers, at most three documents per query, 100-word windows and a 0.5 nats/token long-form threshold. A single-worker rerun can use `--data-dir`, `--out-dir`, `--revision`, `--retriever wikipedia` and `--user-agent`. Wikipedia access requires network connectivity and polite request rate limiting. The corpus and dataset hosting can change over time, so the committed splits and labels, not a new collection, are the reproducibility reference for reported model comparisons.

## Reproducibility notes and limitations

- Training, validation and test partitions are separate; validation selects estimator architecture/epoch/calibration/thresholds. The test set has been examined in multiple studies; independent confirmation on fresh data and multiple training seeds is future work. The archived adapter comparison uses the predetermined final epoch and strict `p_search > 0.5`, not a threshold selected on test.
- Retrieval evaluation uses original stored evidence. The results do not validate new query generation, live Wikipedia performance or response-time reductions.
- Accuracy relies on exact/normalized string-match grading, and Dolly/SmolTalk use a likelihood proxy rather than graded binary correctness.
- Factual AUROC excludes the both-wrong factual examples. The budget curves use fixed-score rankings and seeded tie breaking; shared and own-answer outcomes must not be conflated.
- Conversational formatting substantially changes routing decisions. New question styles and unseen templates require further validation before deployment.
- The GPU experiments used one training seed per configuration. Statistical comparisons are conditional on evaluated samples; multiple exploratory analyses and assumed costs limit generalization.

## References and tools

- QueryLM: [pinned model card](https://huggingface.co/Kausp11/querylm-dclm-1.4b/tree/02b81e48f11cc84ab7f38829c700487aec621f79).
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022 ([paper](https://arxiv.org/abs/2106.09685)).
- Mallen et al., *When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories*, ACL 2023 ([paper](https://arxiv.org/abs/2212.10511)).
- Libraries: [PyTorch](https://pytorch.org/), [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/), [Hugging Face Transformers](https://huggingface.co/docs/transformers/), [Datasets](https://huggingface.co/docs/datasets/) and [Requests](https://requests.readthedocs.io/). The LoRA modules are implemented directly in PyTorch.
- Compute: EPFL RCP, Run:ai, NVIDIA PyTorch container 25.05.

We thank our research mentor Kaustubh and EPFL RCP for guidance and GPU access. For the full methodology and interpretation, see the accompanying course report and the [scientific experiment documentation](FINAL_RESULTS.md).
