# QueryLM final results

**The new methods extend the observed accuracy–search frontier in different ways.** Combined LoRA is the strongest adapter at a 50% quota. The hidden-state estimators help most when searches are scarce. The strongest warning comes from the paired form test, where conversational wording reduced combined LoRA’s factual search rate from 68.33% to 19.00%.

The evidence supports a claim about **fixed evidence and search counts**. All methods reuse passages from the original labeling run. The experiment does not measure live query quality, response time, energy or GPU savings.

## 1. Completion audit

I checked collection `20261215-175457-24406-W5VlOB3E` under `.rcp/results/` against [the job script](rcp/job.sh). **All three full jobs and the preceding smoke test completed their scheduled stages.** Each has a DONE marker, a matching SUCCESS line, exit code zero and an A100-SXM4-40GB log. No failed stage or interrupted trace was evident.

| Run | Evidence checked | Result |
|---|---|---|
| Smoke | 32 training examples, 7 updates, nonzero gradient, checkpoint check, 16 validation rows with 13 graded | Passed |
| Combined ×10 | 579 updates, two epochs, verified checkpoint, validation, adapter reload, test, four paired form comparisons | Passed |
| Combined ×1 | Same training digest and schedule, verified checkpoint, validation, adapter reload and test | Passed |
| Hidden states | Final-block arrays logged for 16,000 / 2,000 / 2,000 rows × 2,048 dimensions, both estimator histories, selected predictions, calibration, cost, abstention and plots | Passed |

The new full LoRA evaluations each contain 3,000 validation and 3,000 test rows, including 2,000 graded per split. I checked IDs, sources, grading, decisions and all stored curve points in seven adapter evaluations, including both archived test runs and smoke. Regrading saved answers reproduced the correctness fields. The selected MLP exports for both studies matched the 2,000 graded test IDs and reproduced their diagnostics and policies. The validation-only smoke run had one class for the relevant labels, so its undefined AUROC is expected.

The downloaded bundle excludes adapter and optimizer checkpoints and raw hidden arrays. Checkpoint integrity and hidden-array alignment are supported by the logged checks and [extraction code](retrieval/hidden.py). They cannot be independently reloaded here. Hidden logistic has summary results and a saved paired comparison at 50%, with no per-question probability export. The local analysis recreated feature-only logistic scores on CPU and checked them against the archived metrics and quotas. [Audit and training traces](results/final/audit.json) · [Evaluation reconciliation](results/final/adapters.csv)

## 2. What changed with combined supervision?

All accuracy and search percentages below use 2,000 test questions, 500 each from PopQA, NQ-Open, TriviaQA and GSM8K. The 1,000 Dolly and SmolTalk rows have likelihood-based proxy labels and no binary answer grades. The adapter uses its own two generated answers in the first comparison. “Shared” applies only its decisions to the original few-shot answer pairs.

| Adapter | Direct | Always retrieve | Default accuracy | Search | Shared accuracy | Factual AUROC | Default utility |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dataset labels | 13.40% | 24.75% | **24.60%** | 74.90% | 22.15% | 0.5880 | 0.20855 |
| Model labels | 12.15% | 22.15% | 21.65% | 60.40% | 22.15% | 0.8221 | 0.18630 |
| Combined ×10 | 13.45% | **25.35%** | 22.75% | 51.20% | 21.30% | **0.8297** | 0.20190 |
| Combined ×1 | 13.60% | 25.20% | 22.30% | **47.30%** | 21.20% | 0.8041 | 0.19935 |

Default LoRA searches at a score strictly above 0.5. Utility is accuracy minus 0.05 times the fraction searched. The default dataset model still has the highest accuracy and utility among these four default policies. Factual AUROC measures ranking against explicit base model labels on 490 questions. It excludes 1,010 factual questions where both base answers failed.

- **Against model LoRA**, combined ×10 got 455 versus 433 correct while using 1,024 versus 1,208 searches. Its +1.10 percentage point accuracy difference has a paired 95% interval of −0.05 to +2.25. The search difference was −9.20 points [−10.55, −7.85]. Utility increased by 0.01560 [0.00422, 0.02725].
- **Against dataset LoRA**, ×10 saved 474 searches but lost 37 correct answers. The accuracy difference was −1.85 points [−2.90, −0.85]. Utility changed by −0.00665 [−0.01692, +0.00358].
- **Generation matters.** On identical base outcomes at the defaults, ×10 trailed model LoRA by 0.85 points. Applying the original model router to the combined answer pairs gave 24.05%, versus 21.65% on its own pairs at the same 60.4% search rate. This [crossed replay](results/final/crossed.csv) isolates the effect of changing the saved answers at fixed decisions. It is a post hoc diagnostic.

### Exact quotas with each adapter’s answers

| Search quota | Dataset | Model | Combined ×10 | Combined ×1 |
|---:|---:|---:|---:|---:|
| 25% | 17.05% | 16.40% | 17.50% | **17.75%** |
| 50% | 20.95% | 20.90% | **22.70%** | 22.50% |
| 60.4% | 23.20% | 21.65% | **23.80%** | 23.55% |
| 74.9% | 24.60% | 22.10% | **25.20%** | 25.10% |

At 1,000 searches, ×10 beat dataset LoRA by 1.75 points [0.65, 2.90] and model LoRA by 1.80 [0.75, 2.90]. Under shared outcomes its advantage over model LoRA was just 0.10 [−0.30, 0.50]. The evidence for improved answer generation is stronger than for improved routing over the original model-label policy. The two own-answer differences have nominal exact p-values 0.0035 and 0.0017, respectively. They do not survive the broad 112-comparison adjustment described below.

![Exact quotas with own and shared outcomes](results/final/budgets.png)

[All adapter quotas](results/final/matched_own.csv) · [Per-dataset counts, intervals, fixes and harms](results/final/by_source.csv)

## 3. Retrieval-value estimation on identical answers

The input expansion adds 2,048 hidden coordinates to ten pre-answer confidence and question features. Both estimators predict direct and retrieved correctness separately. They rank by the difference. Validation joint binary cross-entropy (BCE) selected the MLP in both feature sets. The hidden logistic model remains a useful comparator.

The common generator scored 12.40% without search and 22.15% with universal search. Retrieval fixed 254 answers and harmed 59. The best action in hindsight would give 25.10% with 12.70% search. That oracle uses outcomes and is ineligible for the frontier.

| Router or score | 10% | 25% | 50% | 60.4% | 75% |
|---|---:|---:|---:|---:|---:|
| Seeded random | 13.30% | 14.95% | 17.50% | 18.65% | 19.75% |
| First answer token entropy | 14.05% | 16.55% | 20.70% | 21.25% | 21.95% |
| Dataset LoRA | 13.60% | 15.55% | 19.35% | 21.00% | 22.15% |
| Model LoRA | 13.75% | 16.95% | 21.20% | **22.15%** | **22.20%** |
| Combined ×10 | 13.70% | 16.80% | 21.30% | 22.05% | **22.20%** |
| Combined ×1 | 13.55% | 16.50% | 21.40% | 21.85% | 22.15% |
| Feature logistic | 15.20% | 17.55% | 20.30% | 21.05% | 21.75% |
| Feature MLP | 15.50% | 18.00% | 20.40% | 20.85% | 21.75% |
| Hidden logistic | 15.90% | 18.90% | **21.70%** | 21.75% | 21.80% |
| Hidden MLP | **15.95%** | **18.95%** | 21.50% | 21.70% | 21.60% |

The strongest simple entropy baseline requires another forward pass at the answer cue. Decision-position entropy scored only 15.55% at 50% search. Full-draft surprisal scored 19.00% and requires answer generation. [All scores at 23 common quotas](results/final/matched_shared.csv)

**The low-budget gain depends on which datasets receive searches.** At 500 searches, the hidden MLP beat model LoRA by 2.00 points [0.90, 3.15], with 83 wins and 43 losses (exact p = 0.000464, Holm-adjusted p = 0.0445). It corrected 147 base failures and spoiled 16 correct answers. Model LoRA corrected 96 and spoiled five. The hidden MLP allocated 270 searches to TriviaQA versus 90 for model LoRA. It gained 50 correct there, gained six on PopQA and lost 16 on NQ-Open.

When both methods were constrained to model LoRA’s per-source counts, the advantage fell to 0.80 points [−0.10, 1.75]. At the hidden MLP’s per-source counts it was 0.75 [−0.15, 1.70]. This [diagnostic](results/final/within_source.csv) uses source identity only for the comparison. The global gain alone cannot establish better within-dataset judgments.

**At 1,000 searches**, hidden MLP gained 1.20 points [0.25, 2.15] over feature logistic and 1.10 [0.25, 2.00] over feature MLP. Against model LoRA the gap was +0.30 [−0.50, 1.10], or six extra answers. The downloaded 2,000-resample interval for hidden MLP minus hidden logistic was −0.20 [−0.90, 0.55]. There is no clear winner between the hidden heads.

![Paired differences with 95 percent intervals](results/final/paired.png)

### Cost rule and frontier

At penalty 0.05, searching when predicted gain exceeds the penalty gave the following shared-answer results. A validation-optimized cutoff of 0.04388 for hidden MLP raised search to 53.95% and lowered utility to 0.18703. The analytic cutoff performed slightly better on this test set.

| Policy | Accuracy | Search | Utility |
|---|---:|---:|---:|
| Never / always | 12.40% / 22.15% | 0% / 100% | 0.12400 / 0.17150 |
| Model LoRA default | 22.15% | 60.40% | 0.19130 |
| Feature logistic | 21.95% | 81.10% | 0.17895 |
| Feature MLP | 21.75% | 75.00% | 0.18000 |
| Hidden logistic | 21.80% | 58.60% | 0.18870 |
| Hidden MLP | 21.50% | 51.45% | 0.18928 |

A point is dominated when another uses no more searches and achieves at least as much accuracy, with one strict improvement. The frontier takes the best accuracy at or below each cap. Exact quotas can force harmful searches. A frontier computed after seeing test outcomes describes the sample and must not be used to choose a deployment threshold.

- **Adapter systems.** Both new defaults dominate the original model-label default on point estimates. Dataset LoRA still offers higher accuracy at its default. Scanning all integer quotas, at a 50% cap the best original result was 20.95%. Combined ×10 reached 22.75% with 994 searches. At 75%, the best increased from 24.70% to 25.25%.
- **Controlled routing.** On the 23 shared quotas, hidden logistic or hidden MLP raises the previous envelope at every sampled positive cap through 50%, by 0.45–1.10 points. At 55%, 60% and 60.4%, model LoRA sets the frontier. Combined ×10 reaches 22.35% at 65%, just 0.20 points above the best earlier result at or below that cap. Small frontier differences are sensitive to ties and sampling.

![Observed accuracy versus maximum permitted search rate](results/final/frontier.png)

[Common-grid frontier](results/final/frontier_grid.csv) · [All integer caps with row scores available](results/final/caps.csv) · [Penalty and budget sweeps](results/final/cost.csv). Hidden logistic appears only in the common-grid frontier because its individual scores were unavailable.

## 4. Decision weighting and training

The two combined configurations differ only in decision weight. They share a training digest, seed 0, rank 16, alpha 32, learning rate 0.0002, 4,096-token micro-batches, four-step accumulation, 144 adapted layers, 14.2M trainable parameters, no chat augmentation and no oversampling. Of 24,000 training rows, 107 exceeded the length limit. Of 23,893 retained rows, 8,002 missing decisions were masked and 15,891 supervised, including 2,164 positives. Both models took 290 + 289 updates.

| Diagnostic | ×10 | ×1 |
|---|---:|---:|
| Epoch 2 decision / query / answer validation CE | 0.1995 / 0.1085 / 1.2947 | 0.2263 / 0.1072 / 1.2818 |
| Validation decision AUROC on 667 unmasked sampled rows | 0.9418 | 0.9233 |
| Full validation factual AUROC on 501 labels | 0.8043 | 0.7690 |
| Full validation accuracy / search | 22.10% / 51.40% | 21.90% / 47.60% |
| Test accuracy / search | 22.75% / 51.20% | 22.30% / 47.30% |

Increasing the weight improved factual AUROC by 0.0256 [0.0077, 0.0435]. The improvement over the original model-label router was only 0.0075 [−0.0054, 0.0204]. The higher weight traded 78 additional searches for nine more correct answers. At defaults, ×10 minus ×1 was +0.45 points [−0.40, 1.30] in accuracy and +0.00255 [−0.00565, 0.01070] in utility. At 50% search, the accuracy gap shrank to +0.20 [−0.60, 1.00]. The weight affects operating rate and discrimination more clearly than answer accuracy.

The original dataset run took 579 updates. The model-label run skipped unlabeled cases, repeated search examples three times and took 492 updates on 20,219 examples. Both combined runs reduced validation token loss from 2.019 to about 1.04. Different objectives and supervised populations make raw losses across modes hard to compare. Hidden validation trajectories were noisy, especially logistic regression, whose raw validation BCE rose above 1.3 during training. Selecting the best validation epoch was material.

![Training trajectories and estimator validation losses](results/final/training.png)

[Training table](results/final/training.csv) · [Correlated factual AUROC differences](results/final/auc_diffs.csv)

## 5. Calibration, gain and abstention

All head metrics are on test after validation temperature selection. Each cell with two values lists direct first and retrieved second. ECE uses ten equal-width bins.

| Estimator | Epoch | Joint validation BCE | Test BCE | Brier | AUROC | ECE |
|---|---:|---:|---|---|---|---|
| Feature logistic | 23 | 0.4183 | .3377 / .4598 | .1008 / .1502 | .7281 / .7511 | .0093 / .0335 |
| Feature MLP | 38 | 0.4058 | .3286 / .4402 | .0986 / .1437 | .7587 / .7815 | .0148 / .0313 |
| Hidden logistic | 13 | 0.3517 | .2711 / .4151 | .0797 / .1342 | .8569 / .8137 | .0188 / .0223 |
| Hidden MLP | 17 | 0.3491 | .2655 / .4183 | .0784 / .1349 | .8662 / .8161 | .0261 / .0382 |

Hidden MLP reduced mean test BCE by 0.0425 [0.0275, 0.0574] and Brier error by 0.0145 [0.0089, 0.0201] versus feature MLP. Its temperature of 1.2 for each head reduced raw ECE from .0287 / .0442 to .0261 / .0382. Both ECE values still exceed the feature MLP’s. Hidden logistic had better calibration than hidden MLP, especially after scaling its retrieved logits by temperature 1.6.

The hidden MLP predicted 15.01% direct and 25.97% retrieved correctness on average, versus 12.40% and 22.15% observed. In the lowest predicted-gain decile it predicted a loss of 8.98 points but retrieval gained 7.00 [1.50, 12.50]. In the highest it predicted +46.82 versus +35.50 [27.50, 43.00]. Good head discrimination does not guarantee reliable gains at the tails.

![Hidden probabilities and gain calibration](results/final/calibration.png)

[Raw and calibrated diagnostics](results/final/calibration.csv) · [Paired proper-score changes](results/final/probability_diffs.csv) · [Gain deciles](results/final/gain_bins.csv)

At retrieval penalty 0.05 and abstention payoff 0.15, validation selected 0.18361 as the cutoff on the better answer value for hidden MLP. Abstentions count as zero correct.

| Policy | Coverage | Selective accuracy | Overall correct | Search | Utility |
|---|---:|---:|---:|---:|---:|
| Hidden MLP, no abstention | 100% | 21.50% | 21.50% | 51.45% | 0.18928 |
| Hidden MLP, analytic | 47.80% | 38.18% | 18.25% | 34.45% | 0.24358 |
| Hidden MLP, tuned | 43.75% | 40.23% | 17.60% | 31.50% | 0.24463 |
| Feature MLP, tuned | 52.65% | 35.14% | 18.50% | 52.25% | 0.22990 |

The tuned hidden policy declined 1,125 questions and answered 352 correctly out of 875 attempted, down from 430 correct without abstention. The utility improvement depends on the assumed reward. Different coverages make selective accuracy alone a poor comparison. [All decline rules](results/final/abstention.csv)

## 6. Robustness

Conversational wrappers changed 794 of 1,500 factual decisions for combined ×10 (52.93%, Wilson 95% interval 50.40–55.45%). **767 switched from search to direct and only 27 switched the other way** (paired exact p < 10⁻¹⁸⁰). The search rate fell 49.33 points. The adapter made zero searches or flips on GSM8K chat, generated arithmetic chat and arithmetic rewrites, each with 500 pairs. The upper Wilson bound for each zero flip rate is 0.76%.

The separate text-only logistic control flipped 7.2% of factual, 3.8% of GSM8K, 51.4% of arithmetic chat and 81.2% of arithmetic rewrite decisions. It is a six-feature control with a different decision rule. There are no rewritten outcomes, no hidden-estimator or ×1 form tests, and no original adapter paired outputs in this collection. Accuracy under rewriting and relative robustness across adapters remain unknown.

![Paired decisions and risk–coverage curves](results/final/robustness.png)

[Paired direction counts and tests](results/final/robustness.csv)

## 7. Scientific audit and uncertainty

- **Split isolation.** The loader checked all 30,000 IDs and normalized questions. An additional punctuation-insensitive comparison among graded questions found no exact train–test duplicates or exact matches to the two few-shot prompts. The code uses training-only preprocessing, question and decision-position features, then validation epoch, temperature and threshold selection. I found no direct reference, passage or correctness input in the pre-retrieval estimators. Paraphrases, model pretraining contamination and undisclosed changes to remote code cannot be excluded.
- **Repeated evidence.** Among 2,000 test rows, 64 PopQA subjects matched normalized training subjects, 10 queries matched after normalization, and 149 nonempty passages exactly matched graded training passages. Another 125 passages were empty, including 96 GSM8K rows. A search counts even when it yields nothing. Excluding repeated and empty passages leaves 1,726 rows. At a reranked 50% quota, combined ×10 still beats model LoRA with own answers, 24.86% versus 23.17%. At a 25% cap, hidden MLP still beats model LoRA on shared answers, 20.80% versus 18.83%. This [sensitivity check](results/final/sensitivity.csv) also changes the source mix.
- **Target mismatch.** Combined generation follows the dataset route even when the model decision target differs. The causal decision token cannot see later evidence. Long-form likelihood proxies and GSM8K both-wrong negatives still affect training. Factual AUROC excludes the majority of factual rows. Across all graded questions, [AUROC for a retrieval fix](results/final/ranking.csv) is 0.677 for combined, 0.683 for model LoRA and 0.746 for hidden MLP. This is a different target from factual AUROC and ignores harm magnitude.
- **Evaluation discrepancies.** The archived decision uses `> 0.5` while each stored threshold curve uses `>= 0.5`. Exact ties number 0, 11, 14 and 13 for dataset, model, ×10 and ×1. The inclusive curve reports 51.90% search and 22.85% correct for ×10, versus the strict headline 51.20% and 22.75%. The separate robustness pass reports 1,025 original factual searches versus 1,024 in the test rows. Batch-dependent numerical differences are plausible, but paired row scores are absent. I kept the paired and standard denominators separate. Logs also warn about tokenizer class, deprecated dtype and scalar conversion. No failure was recorded.
- **Statistical scope.** Exact quotas sort scores with seeded tie-breaking (17). [Paired tables](results/final/paired.csv) use 10,000 question bootstrap samples (seed 2026) on fixed assignments, two-sided exact McNemar tests on discordant correctness and Holm adjustment across 112 accuracy contrasts. Intervals are pointwise. AUROC differences use correlated positive and negative placements with normal intervals. Individual accuracy and flip intervals use Wilson scores. The supplementary source, calibration and robustness analyses are exploratory. Intervals omit retraining, reranking under a changed sample, shared entities, retrieval variation and dataset shift. The same validation set supported multiple choices and the test set was already examined in the prior project. No threshold was selected from the test frontier.

## 8. Recommended final report

1. **Main results** should show the two matched-budget panels and the native defaults. Lead with the 50% adapter comparison and the 25% hidden comparison, including the per-source allocation control. Keep the original dataset LoRA as the high-accuracy default baseline.
2. **Main limitations** should give the factual chat collapse and the sign reversal in the lowest predicted-gain decile prominent space. They constrain claims about semantic need and calibrated decision making.
3. **Supporting results** should include the decision-weight ablation and hidden logistic comparator. Put full quota and cost sweeps, training traces, sensitivity tables and abstention in the appendix unless selective answering is a central research question.
4. Exclude smoke metrics from scientific comparisons. The optional multi-step pilot has no live trajectories. Avoid claims about live retrieval, generalization to new generators, measured compute savings or universal superiority.

[Reproduction and handover](TEAM_HANDOVER.md) · [Original protocol](EXPERIMENTS.md) · [Analysis code](retrieval/final.py). AI-assisted development and analysis were used; the course report will document the specific tools and contributions. The reported GPU measurements come from the supplied collection.
