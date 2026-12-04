# Adaptive LLM Routing

COMP 345 term project (Fall 2026). **Can a lightweight classifier look at a question's embedding and
predict, before any LLM runs, which model should answer it, so we spend less without losing accuracy?**

## Team

| Name | NetID |
|---|---|
| Varshini Loganathan | vl37 |
| Ziyad Kazi | zk32 |

**Links**

- Hugging Face model + model card: https://huggingface.co/bob82843/adaptive-llm-router
- Web app (Hugging Face Space): https://huggingface.co/spaces/bob82843/adaptive-llm-routing
- Slides: `slides/` (also presented in recitation)

## Hypothesis

A logistic router on a frozen `all-MiniLM-L6-v2` question embedding can predict whether each model will
answer correctly. Routing each question to the cheapest model that clears a confidence threshold should
stay **within 3 percentage points of always using the large model at ≤ 75% of its estimated cost**.

## What changed since the midterm

| Midterm | Final |
|---|---|
| MATH algebra only, 50 questions (pilot saturated: 98% / 100%) | **MATH Levels 3-5, all 7 subjects + MMLU-Pro**, 400 + 400 questions, fixed 60/20/20 train/validation/test split |
| 2 models, both on Groq | **5 models:** SmolLM2-360M (<500M), Qwen2.5-0.5B (~500M) and Qwen2.5-1.5B (~1B+) run locally with `transformers`; gpt-oss-20B / 120B on Groq |
| No router yet | PyTorch router (BCE + Adam), thresholds chosen on validation, evaluated once on test |
| Notebook only | CLI modules + notebook, `results.py`, tests, HF model card, Gradio web app |

The midterm pilot data and report are preserved in `experiment_results/midterm_pilot/`, and the midterm
notebook in `notebooks/MATH_Adaptive_Routing_midterm.ipynb`.

## Quick start (grading / demo)

```bash
pip install -r requirements.txt        # numpy + pandas only
python results.py                      # prints the core numerical results
python results.py --recompute          # also re-derives the policy table from per-question data and checks it matches
```

Quick inference test (needs `pip install -r requirements-full.txt`):

```bash
python demo_inference.py                                   # routes 3 example questions
python demo_inference.py --question "Solve x^2 - 5x + 6 = 0"
python demo_inference.py --router bob82843/adaptive-llm-router   # load weights from Hugging Face
python demo_inference.py --call                            # also answer with the chosen model (needs a Groq key; the local models are not called by the demo)
```

Web app: the hosted version is the Space linked above (runs fully in the browser). To run the Gradio version locally: `pip install -r requirements-space.txt && python app.py`. The browser version's source is in `static_app/`.

## Method

- **Models** (`routing/config.py`): see table below. All use the same prompt, temperature 0 and a
  2,048-token completion budget. Truncated answers count as wrong.
- **Data:** MATH Levels 3-5 (balanced over 7 subjects, pooled from the official train and test files and
  re-split by us) and MMLU-Pro (balanced over 14 categories). Gold answers never appear in prompts.
- **Grading:** last `\boxed{}` compared with Math-Verify 0.9.0 (plus a normalised string match) for MATH;
  final `Answer: X` letter for MMLU-Pro. Hand-reviewed decisions can go in `data/manual_overrides.csv`.
- **Router:** `p_k(x) = σ(w_k·x + b_k)`, one logistic head per model on a frozen 384-d embedding, trained
  with binary cross-entropy and Adam (`routing/router_model.py`). Weight decay and the stopping epoch are
  chosen on validation loss.
- **Routing rule:** send the question to the **cheapest model with predicted P(correct) ≥ τ**, otherwise
  to `gpt-oss-120b`. τ is the cheapest value whose *validation* accuracy is within 3 points of always-large.
- **Baselines:** always-each-model, random 50/50 (20B/120B), random uniform, random with the *same model
  mix as the router* (tests whether the router uses the question at all), a question-length heuristic with
  a validation-chosen cutoff, and oracle upper bounds.
- **Cost:** `(input_tokens × price_in + output_tokens × price_out) / 1e6`, plus the embedding call for
  learned routers. These are **estimates**; free tiers cost nothing.

| Model | Params | Served via | Price in / out ($ per 1M tok) | Price basis |
|---|---|---|---|---|
| SmolLM2-360M-Instruct | 0.36B | local `transformers` | 0.0078 / 0.0584 | **assumed**: Llama-3.2-1B rate scaled by parameter count |
| Qwen2.5-0.5B-Instruct | 0.49B | local `transformers` | 0.0107 / 0.0794 | **assumed**: same scaling |
| Qwen2.5-1.5B-Instruct | 1.54B | local `transformers` (ungated) | 0.0335 / 0.2495 | **assumed**: same scaling |
| gpt-oss-20B | ~21B | Groq | 0.075 / 0.30 | published |
| gpt-oss-120B | ~117B | Groq | 0.15 / 0.60 | published |

The three local models have no live per-token price, so their costs rest on stated assumptions; change
`_scaled_price` in `routing/config.py` if you want a different one. These are all estimated costs especially since we 
used free accounts, so take it with a grain of salt! 

## Reproducing the experiment

```bash
pip install -r requirements-full.txt
export GROQ_API_KEY=...   # never commit keys

python -m routing.data --n-math 400 --n-mmlu 400     # data/questions.jsonl  (seed 345)
python -m routing.collect --dry-run                  # how much is left to collect
python -m routing.collect --models gpt-oss-20b,gpt-oss-120b      # Groq
python -m routing.collect --models smollm2-360m,qwen2.5-0.5b,qwen2.5-1.5b   # local GPU
python -m routing.labels                             # data/labels.csv
python -m routing.embed                              # data/embeddings.npy, router overhead
python -m routing.train_router                       # results/*.csv, artifacts/router/
python results.py
```

`notebooks/run_full_pipeline_colab.ipynb` runs the same steps in Colab. Collection is **resumable**:
each response is cached under a hash of the exact request, so re-running skips finished work. Set
`ROUTING_RESPONSES_DIR` to keep raw responses on Drive.

`notebooks/teammate_collect_colab.ipynb`, `notebooks/run_qwen2.5-0.5b_colab.ipynb` and `notebooks/run_qwen2.5-1.5b_colab.ipynb` are helper notebooks we used to split response collection across both team members' Colab GPUs because of free-tier usage limits. Technically, you don't need them, but they have commands listed in there for the project owners for you to understand which one is the original file and how to transfer responses so one notebook has all that you need. Each one collected a share of the questions into shared storage. The cached responses were then combined, so every model has answers for all 800 questions. To reproduce the experiment, `run_full_pipeline_colab.ipynb` or the commands above are enough.

### Computational resources

| Step | Hardware | Notes |
|---|---|---|
| `results.py`, tests | any laptop | numpy + pandas, under a second |
| Groq collection | any machine with internet | network-bound. **Check your Groq console for current free-tier token limits**: they can force collection to span several days, in which case re-run the command daily or use a pay-as-you-go key (the 50-question pilot cost about $0.025 in total at list prices, but harder questions use more tokens) |
| Local models (SmolLM2, Qwen 0.5B, Qwen 1.5B) | one GPU, e.g. free Colab T4 (<2 GB VRAM used); CPU works but is slow | greedy decoding in batches of 16; runtime is dominated by how often a small model rambles to the 2,048-token cap |
| Embeddings | CPU | MiniLM-L6, about 1.2 MB of output |
| Router training | CPU, seconds | 384 × 5 weights |
| Python | 3.10+ | key packages: torch, transformers, sentence-transformers, datasets, math-verify 0.9.0 |

Seeds: everything is seeded (`SEED = 345`). Temperature 0 does not guarantee bit-identical API
responses over time, which is why the collected responses are cached and the derived CSVs are committed.

## Repository layout

```
results.py                  prints the core numerical results (hard requirement)
demo_inference.py           quick inference test for the demo
app.py                      Gradio web app (local or Hugging Face Space)
routing/
  config.py                 models, prices, datasets, seeds, prompts
  data.py                   build + split the question set
  providers.py              Groq / Cloudflare / HF Inference / local transformers
  collect.py                resumable response collection
  grading.py, labels.py     grading and data/labels.csv
  embed.py                  frozen MiniLM embeddings + measured router overhead
  router_model.py           PyTorch router training (numpy at inference)
  policies.py               routing policies, evaluation, bootstrap CIs (numpy)
  train_router.py           train, select thresholds on validation, evaluate on test
  inference.py              load weights and route one question (no torch)
scripts/hf_publish.py       upload weights + model card; deploy the Space
static_app/                 in-browser demo (transformers.js + router.json weights)
notebooks/                  midterm notebook and Colab full-pipeline notebook
slides/                     presentation
model_card/                 model card template (filled from results CSVs)
data/  results/  artifacts/ questions, labels, embeddings · all result tables · router weights
experiment_results/midterm_pilot/   midterm pilot data and report
tests/                      pytest suite (grading, policies, pipeline, publishing)
```

## Hugging Face and web app

```bash
export HF_TOKEN=hf_...                    # write token
python scripts/hf_publish.py model --repo-id bob82843/adaptive-llm-router \
    --github-url https://github.com/varshinilogan/project234 --space-url https://huggingface.co/spaces/bob82843/adaptive-llm-routing
python scripts/hf_publish.py space --repo-id bob82843/adaptive-llm-routing --router-repo bob82843/adaptive-llm-router
python scripts/hf_publish.py static --repo-id bob82843/adaptive-llm-routing   # free static (in-browser) Space from static_app/
```

The model card is generated from `results/*.csv` (so its numbers match `results.py`) and the script
refuses to publish without real results. The router weights are tiny (about 2k parameters). Add
`GROQ_API_KEY` as a Space *secret* if you want the demo to answer with the chosen model.

## Results

Run `python results.py` for the full tables (no API keys needed). Held-out test split, n = 160;
95% intervals are paired bootstrap; costs are estimates from token counts × price.

| Policy | Accuracy % | 95% CI | Δ vs large (pp) | Cost vs large |
|---|---|---|---|---|
| Always gpt-oss-120b | 71.9 | [65.0, 78.8] | 0.0 | 1.00 |
| Always gpt-oss-20b | 62.5 | [55.0, 69.4] | -9.4 | 0.60 |
| Always qwen2.5-1.5b | 33.1 | [26.2, 40.6] | -38.8 | 0.23 |
| Always qwen2.5-0.5b | 19.4 | [13.8, 25.6] | -52.5 | 0.07 |
| Always smollm2-360m | 3.8 | [1.2, 6.9] | -68.1 | 0.05 |
| Length heuristic (20b / 120b) | 66.2 | [58.8, 73.1] | -5.6 | 0.73 |
| Learned router, 2 models | 64.4 | [56.9, 71.2] | -7.5 | 0.74 |
| Learned router, all 5 models | 64.4 | [56.9, 71.9] | -7.5 | 0.77 |
| Random, same mix as router (all 5) | 65.4 | – | -6.4 | 0.76 |
| Oracle, all 5 models | 81.9 | [75.6, 87.5] | +10.0 | 0.60 |

**Target (within 3 pp of always-large at ≤ 75% of its cost): not met.** The 2-model router costs
73.8% of large (ok) but is 7.5 pp less accurate; the 5-model router misses on both.

Findings: (1) the router does no better than random routing with the same model mix, and below the
simple length heuristic; (2) a dataset/MATH-level baseline predicts correctness better (AUROC
0.69–0.73) than the question embedding (0.54–0.73), so the embedding adds little beyond knowing the
dataset and level; (3) the oracle shows routing headroom exists (81.9% at 60% of the cost), but this
router cannot find it from the question alone.

## Limitations

- Test split is about 160 questions: confidence intervals are wide; read differences accordingly.
- Automatic grading can mis-grade equivalent answers; truncated answers are counted wrong by design.
- MATH and MMLU-Pro may be contaminated in the pretraining data of the routed models.
- Two of the three small models come from the Qwen2.5 family, so they are less independent than three unrelated models would be; the largest small model is 1.5B, a loose reading of "~1B".
- Local-model latency is amortised over a GPU batch and is not comparable to API latency; the three local-model prices are assumed.
- The router predicts difficulty for these models, prompts and budget only.
- Failure analysis lives in `results/failure_analysis.csv` and the "Routing outcomes" section of `results.py`.

## Midterm pilot (for reference)

50 MATH algebra questions: gpt-oss-20B 98%, gpt-oss-120B 100%, always-small saved 40.3% of estimated cost.
The pilot showed the two models are nearly tied on easy algebra, which motivated the harder data.
