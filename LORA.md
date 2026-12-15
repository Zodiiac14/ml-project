# Combined LoRA supervision

The combined run uses one sequence per eligible training question. Its teacher-forced context follows the dataset policy. For factual questions this includes the stored query and passage. Other questions use the direct answer format. Both paths use the original gold answer. The existing token truncation and length filters apply.

The retrieval target comes from the saved model label. A factual question with label 0 therefore predicts `Answer` at the decision position, even though the model sees `<WEB_QUERY>` as context when learning to write the subsequent query. The causal mask prevents seeing that context while predicting the decision. The first token receives exactly one target, or none when the label is null. This retains the original explicit GSM8K no-lookup labels and Dolly/SmolTalk likelihood proxies. The latter are auxiliary routing supervision only. They are excluded from correctness evaluation.

| Predicted token | Default weight |
|---|---:|
| Decision from the model label | 10 |
| Missing decision, question, passage and search answer cue | 0 |
| Query content and closing tag | 1 |
| Direct answer cue after the first token, gold answer and untruncated EOS | 1 |

Each micro-batch uses a weighted sum of token cross-entropies divided by its total target weight. The existing optimizer accumulates four such micro-batches. Validation logs unweighted token cross-entropy per group and excludes masked decisions from decision metrics. Set `--decision-weight 1` in a separate run to test whether the default overemphasizes the decision. `--query-weight` and `--answer-weight` are independently configurable.

## Comparability and recovery

Use the pinned base revision and Run:ai commands in [RUN_RCP.md](RUN_RCP.md). The full default uses rank 16, alpha 32, all eligible layers, no adapter dropout, learning rate 0.0002, seed 0, two epochs and a 4,096-token micro-batch budget subject to the GPU memory check. The combined route uses no oversampling, as in the dataset run. The checked-in dataset run used 23,893 examples and 579 optimizer steps. The model run skipped missing labels and repeated search examples three times, yielding 20,219 examples and 492 steps. Read `adapter_config.n_train`, `n_decisions` and `steps_per_epoch` in the new evaluation files to verify the actual budgets.

Training logs and adapters are local to the chosen output directory. The combined checkpoint retains adapter, optimizer, scheduler, batch position and PyTorch random states. Rerun with identical settings after interruption. If interrupted on purpose with `--max-steps`, omit that flag to finish. A changed training digest or incompatible configuration fails closed. Logs append on restart and may duplicate entries after the last saved checkpoint. The final checkpoint stays available to skip training if evaluation needs to restart.

The default comparison uses the predetermined final epoch and the legacy strict probability threshold above 0.5. Use validation for any future tuning before reporting test performance. Evaluation uses the stored evidence, with freshly generated adapter answers and a separate `base_outcomes_with_adapter_decisions` metric using the fixed original answer outcomes. The factual AUROC compares probabilities with explicit model labels on factual questions. No Wikipedia calls occur.

For an optional robustness ablation, add `--chat-fraction 0.3` to a separate combined training run. This deterministically wraps a fraction of training factoids and math questions using the seed, ID and `form_test.chat`. It replaces the prompt in place without duplicating examples. Labels and passages are held fixed. Validation and test inputs remain unchanged. Exposure to the same wrapper templates limits interpretation as generalization to unseen styles.

## Local checks

Run `OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_combined.py -v` with CPU PyTorch and NumPy. The synthetic fixture verifies masks, loss gradients, validation accounting, input and target disagreement in both directions, legacy routes, augmentation isolation and exact CPU restart with dropout. It exercises the CLI and adapter reload with a tiny stub model. It cannot establish CUDA compatibility or real model performance.
