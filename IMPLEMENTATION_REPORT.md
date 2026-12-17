# QueryLM retrieval study

**The MLP improved over random routing at equal search volume. The existing model-label LoRA remained competitive.** At a quota of 1,000 searches on 2,000 questions, the MLP got 408 correct, random got 350 and model-label LoRA got 424. The MLP minus random difference was +2.90 percentage points (paired bootstrap 95% interval +1.65 to +4.15). Against model-label LoRA it was −0.80 points (−1.80 to +0.15). These results do not establish an advantage over the learned router.

All new accuracy estimates below replay stored base-model outcomes. Retrieval frequency is a cost proxy. We have no measurements of GPU savings, production latency or new adapter accuracy.

## Archived results verified

Recalculated from per-question records and checked against the two original evaluation summaries. Here each adapter uses **its own answers**. Factual AUROC uses the 490 questions with an explicit model-dependent label among 1,500 factual test questions.

| Archived run | Adaptive accuracy | Search | Factual AUROC |
|---|---:|---:|---:|
| Dataset labels | 24.60% | 74.90% | 0.5880 |
| Model labels | 21.65% | 60.40% | 0.8221 |

The dataset adapter also improves answer generation with fixed passages. Its original 24.60% cannot be attributed solely to its router.

## Controlled policy comparison

We aligned 30,000 examples, then retained the 16,000 train, 2,000 validation and 2,000 test examples with two graded answers. The search passage helped on 254 test questions, hurt on 59, and changed no correctness bit on the other 1,687. Underlying generation is always the archived few-shot base model in this section. Set the retrieval penalty to 0.05. The rightmost column reranks each method to exactly 50% search.

| Policy | Search | Overall correct | Utility | Correct at 50% |
|---|---:|---:|---:|---:|
| Never | 0% | 12.40% | 0.1240 | — |
| Always | 100% | 22.15% | 0.1715 | — |
| Seeded random | 48.75% | 17.35% | 0.1491 | 17.50% |
| Decision entropy | 98.70% | 22.00% | 0.1707 | 15.55% |
| Web token probability | 83.35% | 21.15% | 0.1698 | 18.15% |
| First answer token entropy | 59.85% | 21.30% | 0.1831 | 20.70% |
| Generated draft surprisal | 98.30% | 22.20% | 0.1729 | 19.00% |
| Dataset LoRA decisions | 74.90% | 22.15% | 0.1841 | 19.35% |
| Model LoRA decisions | 60.40% | 22.15% | 0.1913 | 21.20% |
| Logistic gain above 0.05 | 81.10% | 21.95% | 0.1790 | 20.30% |
| MLP gain above 0.05 | 75.00% | 21.75% | 0.1800 | 20.40% |
| Oracle | 12.70% | 25.10% | 0.2447 | 25.10% |

The [machine-readable study](results/offline/results.json) records these comparisons in the confidence, model cost and matched sections. Confidence operating points maximize validation utility. The two LoRA rules use their archived threshold. The separately validation-tuned MLP cutoff yielded 21.10% correct with 65.75% search and utility 0.1781. Global decision entropy ranked fixes poorly (AUROC 0.367). Entropy after prompting the first answer token reached 0.667 but requires another pass.

![Accuracy by matched search budget](results/offline/budgets.png)

## Marginal correctness and cost

The validation-selected MLP used epoch 38 with temperatures 1.00 and 1.10. Logistic regression used epoch 23 with 0.95 and 1.05. Joint validation BCE after calibration was 0.4058 and 0.4183 respectively.

| Model and target | Test BCE | Brier | AUROC | Calibration error |
|---|---:|---:|---:|---:|
| Logistic direct | 0.3377 | 0.1008 | 0.7281 | 0.0093 |
| Logistic retrieved | 0.4598 | 0.1502 | 0.7511 | 0.0335 |
| MLP direct | 0.3287 | 0.0986 | 0.7587 | 0.0148 |
| MLP retrieved | 0.4402 | 0.1437 | 0.7815 | 0.0313 |

| MLP penalty | Search | Overall correct | Utility |
|---:|---:|---:|---:|
| 0 | 96.45% | 22.10% | 0.2210 |
| 0.05 | 75.00% | 21.75% | 0.1800 |
| 0.10 | 50.60% | 20.30% | 0.1524 |
| 0.20 | 14.45% | 16.50% | 0.1361 |
| 0.50 | 0% | 12.40% | 0.1240 |

At penalty 0.05 the MLP's accuracy interval is 20.00–23.61%. The global average hides large source differences.

| Test source (500 each) | MLP search | Overall correct |
|---|---:|---:|
| GSM8K | 9.60% | 2.00% |
| NQ-Open | 94.60% | 13.40% |
| PopQA | 99.60% | 24.20% |
| TriviaQA | 96.20% | 47.40% |

## Abstention

At an abstention payoff of 0.15 and search penalty of 0.05, validation selected the same cutoff as the analytic rule. The policy answered 1,053 questions, searched on 1,045 and declined 947. It got 370 correct, down from 435 with no abstention. Selective accuracy reached 35.14% at 52.65% coverage, while **overall correctness fell from 21.75% to 18.50%**. Utility rose from 0.1800 to 0.2299 under this particular payoff. Its attractiveness depends on how users value a declined question.

![MLP calibration and risk versus coverage](results/offline/selective.png)

## Robustness and implementation status

The [text-only logistic ablation](results/paired.json) recomputed features for every edit. Chat wrapping flipped 108 of 1,500 factual decisions (7.2%), 19 of 500 GSM8K decisions (3.8%) and 257 of 500 generated arithmetic decisions (51.4%). Rewriting arithmetic as “Calculate …” flipped 406 of 500 (81.2%). These shifts show sensitivity to surface form in the ablation. No adapter or main MLP predictions on rewritten prompts are available locally.

- [Combined LoRA](LORA.md) preserves legacy routes and uses distinct causal loss targets, masking, optional training-only augmentation, recoverable optimizer state and shared-outcome evaluation.
- [RCP orchestration](RUN_RCP.md) stages a versioned allowlist, requires smoke completion and explicit human verification, and prepares combined training, hidden features plus estimation, and an optional decision-weight ablation. Local dry runs and mock jobs exercised the workflow. No cluster resources were used.
- [Methodology](EXPERIMENTS.md) covers estimators, calibration, uncertainty, evaluation and the optional bounded inference pilot. Only mocks were used for the latter. No new retrieval traces exist.

## Checks and limitations

The CPU run reproduced identical tracked artifacts on repeat. Tests cover joins, disjointness, restricted features, calibration, policy arithmetic, paired checks, saved-prediction replay, simulated hidden columns, LoRA masks and gradients, exact interrupted restart with dropout, CLI validation and mock retrieval. Bash syntax, dry-run payloads, duplicate prevention, failure gates, recovery and collection were tested with local stubs. See [final results](FINAL_RESULTS.md) for the completed GPU experiments and latest verification.

The original graders can misclassify plausible answers. Evidence is fixed, true retrieval quality can drift, and most examples fail both ways. Feature patterns correlate strongly with dataset and format. Intervals condition on a single training seed, and the test set was already used in the earlier project. Real CUDA execution, storage, networking, package compatibility, Run:ai scheduling, and GPU performance are unverified. A synthetic hidden-state check establishes data flow only.

## Academic disclosure

AI-assisted development and analysis supported repository inspection, implementation, local experiments, tests, interpretation, figures and documentation. The course report will document the specific tools and contributions. The original team supplied the data, model outcomes, adapters' evaluation files and original code. The new numerical results come from executing the described CPU analyses. Teammates should review the code and disclose assistance according to course requirements.
