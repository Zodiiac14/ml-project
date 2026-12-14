# When to search: teaching QueryLM to decide (CS-433 project)

[QueryLM](https://huggingface.co/Kausp11/querylm-dclm-1.4b) is a 1.4B language model that can write a web search
(`<WEB_QUERY>…</WEB_QUERY>`) and read the result (`<WEB_RESPONSE>…</WEB_RESPONSE>`) before it answers, but on its
own it never chooses to search. We fine-tune it with LoRA so that, after `Question: …\n`, its first token is the
decision: `<WEB_QUERY>` (search Wikipedia first) or `Answer` (answer directly).

## Pipeline

| Step | Script | Output | Time |
|---|---|---|---|
| 1. Collect questions | `collect_datasets.py` | `data/{train,val,test}.jsonl` | minutes (CPU) |
| 2. Label with the model | `label_with_model.py` | `labels/{train,val,test}.jsonl`, `labels/summary.json` | ~7 h on 3 A100-40GB |
| 3. LoRA fine-tuning + evaluation | `finetune_lora.py` | `lora_dataset/`, `lora_model/` | ~15 min per run |
| 4. Form vs content test | `form_test.py` | `form_test/` | ~5 min |
| 5. Tables and figures | `analyze_results.py` | `figures/` | seconds (laptop, no GPU) |

1. **Questions.** Six datasets, 5,000 questions each, split 4,000 / 500 / 500 per dataset.
   Needs search: PopQA, NQ-Open, TriviaQA. No search: GSM8K, Dolly (6 categories, without open/general QA),
   SmolTalk (everyday conversations, rewrite, summarize).
2. **Labels.** For every question QueryLM answers once without search and once with search: it writes its own
   query, we search Wikipedia (top 2 full articles + 1 intro) and paste the best ~100-word window as the passage.
   Short answers are graded by "an accepted answer appears in the output" (GSM8K: the last number).
   Label 1 = search fixes it, 0 = the model knows it (or search hurts), none = wrong both ways on a factual question.
   Dolly/SmolTalk (long answers) get 1 only if the passage makes the reference answer much more likely.
   Most of the time goes to the Wikipedia API, not the GPU.
3. **LoRA.** Own implementation (no peft): rank 16, alpha 32, on all 144 linear layers of the 24 blocks
   (14.2M trainable parameters, 0.54% of the model). Loss on the decision token (weight 10), the query and the answer;
   question and passage are context only. Two runs: `--label-source dataset` (search = factual dataset) and
   `--label-source model` (search = label 1, unlabelled questions skipped, search examples repeated x3).
   Each run ends with an evaluation on the test split.
4. **Form test.** The factual test questions and 500 generated arithmetic questions, each in question format and
   wrapped in the same chat sentences ("Hey, quick question: …"). A router that follows content searches both factual
   versions and neither arithmetic version.

## Results so far (test split)

End to end, on the 2,000 gradable test questions (PopQA, NQ, TriviaQA, GSM8K). Each run uses its own answers.

| | Model labels | Dataset labels |
|---|---|---|
| Never search | 12.2% | 13.4% |
| Always search | 22.1% | 24.8% |
| Router decides (searches) | 21.6% (60%) | 24.6% (75%) |
| Best choice per question (oracle) | 25.1% (13%) | 27.3% (14%) |
| Decision AUROC within factual questions (vs model labels) | 0.82 | 0.59 |

The original model with few-shot examples gets 12.4% without search and 22.1% with search, and never searches on
its own.

- The **dataset-labels router** separates factual questions from the rest almost perfectly (AUROC 0.999), but
  inside the factual datasets it cannot tell what the model knows (0.59). Its training also made the model better at
  reading passages (24.8% vs 22.1% with search).
- The **model-labels router** learned something about the model's own knowledge: it searches 90% of the questions
  where search helps and 54% of those the model already knows (`figures/search_rate_by_outcome.png`). It searches
  81% of the factual questions and keeps 96% of the accuracy gain from search
  (`figures/gain_kept_vs_searched.png`). It cannot recognise the few questions where search hurts.
- On PopQA it predicts the model's labels much better than the "search if the entity is rare" rule from the PopQA
  paper (AUROC 0.87 vs 0.66, only 131 labelled questions).
- Neither router beats "always search" in accuracy. Test sets have 500 questions per dataset, so differences of about
  one point are noise.

## Running it on the EPFL RCP cluster

1. Install the Run:ai CLI and the kubeconfig as described in the RCP wiki (CaaS), then `runai login` and
   `runai config project course-cs-433-<gaspar>`.
2. Find your numeric ids: `ssh <gaspar>@jumphost.rcp.epfl.ch id` (uid and gid).
3. Copy this repository to `~/querylm` in your RCP home, for example from the folder that contains it:
   `scp -r ml-project <gaspar>@jumphost.rcp.epfl.ch:querylm` (the jobs expect `~/querylm`; this works when that
   folder does not exist yet).
4. Submit jobs from the repository folder in Windows PowerShell, with your own ids:

   ```powershell
   powershell -ExecutionPolicy Bypass -File rcp\submit.ps1 -Mode lora -LabelSource dataset -NodePool a100-40g -Gaspar <gaspar> -Uid <uid> -Gid <gid>
   ```

   Modes: `selfcheck`, `pilot`, `full` (labeling, `-Workers 3` for 3 parallel jobs), `merge`, `lora-check`,
   `lora`, `form-test`. Follow a job with `runai logs <job name> --follow`; logs are also written to
   `~/querylm/logs/`. Change the defaults at the top of `rcp/submit.ps1` to avoid typing your ids every time.

Things we learned the hard way:
- Use `-NodePool a100-40g`: the course has no quota on the A100-80G pool, and the NGC 25.05 image no longer
  supports V100 GPUs.
- The Run:ai CLI (v1) re-splits the job command at quotes and backslashes, so `submit.ps1` passes every setting as
  an environment variable and `rcp/run_labeling.sh` does the rest inside the job.
- Do not overwrite `rcp/run_labeling.sh` on RCP while a job is running (bash reads it while running): upload the
  new version elsewhere and `mv` it into place.
- Wikipedia rate-limits fast clients (HTTP 429): requests are sent one at a time with a contact e-mail in the
  User-Agent (`-Email` in `submit.ps1`).

## What is and is not in this repository

Included: all code, `data/` and `labels/` (so step 2 can be skipped), the evaluation outputs of both LoRA runs,
`form_test/` once it has run, and `figures/`.

Not included (too big; on Nikola's RCP home in `~/querylm`): the hidden states saved during labeling
(`labels/*_hidden.npy`, several GB), the LoRA adapters (`lora_*/adapter.pt`, 57 MB each; rerun `-Mode lora`,
~15 min), the Wikipedia caches and the job logs.

## Next steps

1. Read the form test: does each router follow the content or the form of a question?
2. Combined training: learn to read passages from all factual questions (like the dataset run) but the decision
   from the model labels, to get the dataset run's accuracy with fewer searches.
3. If the routers follow form: retrain with part of the training questions rewritten in chat style.
4. Optional: treat "wrong both ways" factual questions as search (`--unlabeled search`), and test on recent facts
   (FreshQA).
