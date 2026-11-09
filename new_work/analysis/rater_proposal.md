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

## Run sheet (prepared 2026-11-07; nothing run on the GPU)

Code `ailabor.analysis.p2_rater`; prompts `rater/prompts.yaml` (for the author's approval);
pins `rater/pins.json` (hub revision and every file's sha256, read from public metadata).

| | Qwen3-30B-A3B-Instruct-2507 (primary) | Gemma 3 27B IT (check) |
|---|---|---|
| Revision | 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe | 005ad3404e59d6023443cb575daa05336842228a |
| Download | 61.1 GB, Apache 2.0, no account | 54.9 GB, gated: needs the author's Hugging Face account, acceptance of the Gemma terms and a token in .env |
| GPU memory (bf16, 8k context) | about 62 GB weights + a few GB KV cache | about 55 GB weights + KV cache |
| Validation calls | 29,067 (9,689 tasks × 3) | 29,067 |
| GPU time, prefix caching on | about 20–40 min | about 1.5–3 h |
| GPU time, no prefix caching | about 3–4 h (about 1,600 prompt tokens a call) | about 10–16 h |

Steps, in order, once the author approves the prompts and says the GPU is free:
1. Download each snapshot at its pinned revision; `python -m ailabor.analysis.p2_rater verify
   <model> <snapshot dir>` must report no bad file.
2. Serve one model at a time with an OpenAI-compatible server and prefix caching (vLLM: `vllm
   serve <snapshot> --served-model-name <model> --dtype bfloat16 --max-model-len 8192
   --enable-prefix-caching --port 8090`; vLLM is not installed and would be logged in
   docs/uninstall.md; or llama.cpp's llama-server, already on the Spark, with a GGUF made from the
   pinned snapshot). Rocky's llama-server holds about 18 GB of the same unified memory; the
   models run one after the other.
3. `python -m ailabor.analysis.p2_rater validate --model <model> --gpu-confirmed "<the author's
   words, date>"` (resumable; checkpoints every 500 items; 200-item determinism rerun); start, end
   and the confirmation go to `rater/runs.jsonl`; then `agreement --model <model>`.
4. Log the run and the agreement in docs/decisions.md, whatever it shows; then the tag.

CPU smoke test (no model, no GPU): `python -m ailabor.analysis.p2_rater smoke` (done
2026-11-07: 24 fake items, resume and determinism checks pass).
