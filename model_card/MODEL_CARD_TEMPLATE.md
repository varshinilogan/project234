---
license: mit
library_name: safetensors
pipeline_tag: text-classification
tags:
  - llm-routing
  - cost-efficiency
  - logistic-regression
  - math
  - mmlu-pro
base_model: sentence-transformers/all-MiniLM-L6-v2
datasets:
  - EleutherAI/hendrycks_math
  - TIGER-Lab/MMLU-Pro
metrics:
  - accuracy
  - roc_auc
---

# Adaptive LLM Router (MiniLM + logistic heads)

A very small routing model from our COMP 345 (Rice University) term project. Given a
question, it predicts the probability that each of {{n_models}} language models will answer it
correctly, **before any LLM is called**. A cascade rule then picks the cheapest model whose
predicted probability clears a threshold, falling back to `{{fallback}}`.

- **Authors:** Ziyad Kazi, Varshini Loganathan
- **Code:** {{github_url}}
- **Live demo:** {{space_url}}
- **Architecture:** frozen `sentence-transformers/all-MiniLM-L6-v2` embedding (384-d) →
  one linear layer with {{n_models}} sigmoid outputs (`p_k = σ(w_k·x + b_k)`). Only {{n_params}}
  parameters are learned. The embedding model and all LLMs are frozen.

## Models being routed between

{{model_table}}

## Intended use and limits

For research and teaching on cost-aware inference. It predicts difficulty for *these* models on
*MATH-style* and *MMLU-Pro-style* questions; it was not trained on other domains, other prompts,
other generation budgets (2,048 tokens, temperature 0) or other model versions, and should not be
assumed to transfer. Predicted probabilities are not guaranteed to be calibrated outside the
training distribution.

## How to use

```python
from huggingface_hub import snapshot_download
import json, numpy as np
from safetensors.numpy import load_file
from sentence_transformers import SentenceTransformer

folder = snapshot_download("{{repo_id}}")
cfg = json.load(open(f"{folder}/config.json"))
w = load_file(f"{folder}/model.safetensors")                  # weight [{{n_models}}, 384], bias [{{n_models}}]
x = SentenceTransformer(cfg["embedding_model"]).encode(["What is 7 * 8?"], normalize_embeddings=True)[0]
p = 1 / (1 + np.exp(-(w["weight"] @ x + w["bias"])))
probs = dict(zip(cfg["model_names"], p))
chosen = next((m for m in cfg["cascade_order"] if probs[m] >= cfg["threshold"]), cfg["fallback"])
```

## Training data and procedure

- **Data:** {{n_total}} questions: MATH (Levels 3–5, all seven subjects) and MMLU-Pro, sampled with seed
  {{seed}}; each question was sent to all {{n_models}} models and graded automatically
  (Math-Verify for MATH, final-letter match for MMLU-Pro). Split by question:
  {{n_train}} train / {{n_val}} validation / {{n_test}} test.
- **Labels:** 1 if model *k* answered correctly under a fixed 2,048-token budget, else 0.
  Truncated answers count as wrong.
- **Loss / optimiser:** binary cross-entropy averaged over questions and models; Adam. Weight decay
  and the early-stopping epoch were chosen on validation loss ({{training_info}}).
- **Threshold τ = {{tau}}:** chosen on the validation split as the cheapest value whose accuracy is
  within {{gap}} percentage points of always using `{{fallback}}`.

## Evaluation (held-out test split, n = {{n_test}})

{{policy_table}}

Cost is an *estimate* from token counts and per-token prices (published for Groq;
assumed for the three locally run models, scaled by parameter count from a Cloudflare rate). Learned-router rows include the
embedding overhead. 95% intervals are paired bootstrap over test questions.

{{verdict}}

## Limitations

Small test set (wide intervals); automatic grading can mis-grade equivalent answers; latency of the
locally run models is amortised over a GPU batch and not comparable with API latency; MATH and
MMLU-Pro may overlap with the pretraining data of the routed models.
