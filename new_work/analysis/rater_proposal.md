# Paper 2 rater: proposal for the author (section 4.4, Q8), 2026-11-05

Not run. Nothing is downloaded or rated until the author approves the models and confirms the
Spark GPU is free (Q8). The models are pinned when the weights are downloaded (repository
revision and the sha256 of every weight file in config/p2_prereg.yaml `rater`). The licences
below are as stated on the model cards and must be checked again at the pin.

## Two candidate open-weight models (both fit the Spark's 128 GB unified memory)

| Role | Model | Why | Licence | Footprint |
|---|---|---|---|---|
| Primary | **Qwen3-30B-A3B-Instruct-2507** (Alibaba, mixture of experts, about 3B active parameters) | Fast (few active parameters), strong instruction following for a three-label rubric, already runs on the Spark for another project, so the serving stack is known | Apache 2.0 | about 61 GB in bf16, about 17 GB at 4-bit |
| Check | **Gemma 3 27B IT** (Google, dense) | A different family and training corpus, so agreement between the two is informative; dense 27B at bf16 fits | Gemma Terms of Use (use restrictions, redistribution of weights conditional; ratings are ours to publish) | about 54 GB in bf16 |

Llama 3.3 70B Instruct is the fallback check model (Llama 3.3 Community Licence). It is stronger
but about three times slower and needs 4-bit quantisation to fit beside other work.

Both models were trained after 2022, so the ratings are an outcome measure, never a treatment
(4.4; recorded in docs/decisions.md as CLAUDE.md requires). Both run at temperature 0 with fixed
seeds under the three prompt wordings, with Eloundou et al.'s rubric verbatim, on vLLM.

## Validation set: 2,000 tasks or all of the held-out half (about 9,600)

Section 4.4 says "existing tasks of a random half of O\*NET occupations". Section 13's run-time
note assumed 2,000 tasks. These are the two readings:

| | 2,000 (seeded subsample of the half) | All tasks of the half (about 9,600) |
|---|---|---|
| Calls (× 3 prompts × 2 models) | 12,000 | about 57,600 |
| GPU time, primary MoE (about 15–30 items/s batched) | about 4–8 min | about 20–40 min |
| GPU time, dense 27B (about 3–6 items/s batched) | about 20–35 min | about 1.5–3 h |
| SE of Cohen's κ (κ near 0.5) | about 0.017 | about 0.008 |
| Tasks per occupation for the occupation-level Spearman (about 460 occupations) | about 4 (noisy occupation means) | about 21 |

**Recommendation: all tasks of the held-out half.** It costs one to three extra GPU hours once.
It is also the literal reading of 4.4. And the occupation-level Spearman, which is the statistic
closest to how exposure is used, is meaningful only with about 20 tasks per occupation. The
throughputs are assumptions, measured on 50 items when the models are pinned. The H2 items add
about 18 calls per new task (3 items × 3 prompts × 2 models), and the author subsample adds 150
items.
