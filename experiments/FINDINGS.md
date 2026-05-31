**Summary**
- **Project**: Retrieval-augmented prompting (RAG-style) for BDD-X justifications using DeepSeek-VL pipeline.
- **Goal**: Improve short, factual driving justifications by retrieving similar examples from BDD-X and providing them as in-context demonstrations (lightweight, fast for small models).
- **Artifacts produced**: TF‑IDF retriever + joblib index, FastAPI retriever server, prompt modifications (compact RAG-driver style), inference runner flags (retrieval, oracle, rerank, auto-retry), evaluation helpers and experiment runner, and a small experiments set (10‑sample smoke and 50‑sample runs).

**What I implemented**
- **Retrieval**: `deepseek_on_BDDX/retrieval.py` — TF‑IDF retriever class, `index_bddx.py` created the joblib index at `deepseek_on_BDDX/bddx_examples_index.joblib`.
- **Retriever Service**: `deepseek_on_BDDX/retriever_server.py` (FastAPI) and `deepseek_on_BDDX/retrieval_client.py` (HTTP client) to serve/consume retrieval remotely.
- **Prompt Builder**: `deepseek_on_BDDX/prompt_builder.py` updated with a `rag_driver` compact one-line example format: "Ex1 — Action: X; Justif: Y", plus explicit short-answer instruction.
- **Inference runner**: `deepseek_on_BDDX/run_justification_inference.py` updated with flags: `--use-retrieval`, `--retrieval-host`/`--retrieval-index`, `--retrieval-k`, `--oracle-retrieval`, `--rerank-by-similarity`, and `--auto-retry` (fast retry when output fails simple validation). Also added simple TF‑IDF reranking of generation candidates against retrieved justifications.
- **Postprocessing & validation**: Output normalization, `validate_output()` heuristics (empty, too_long, caption_style, space_collapsed, boilerplate), and `should_self_correct()` used to decide retries.
- **Evaluation**: `deepseek_on_BDDX/eval_metrics.py` (BLEU/METEOR/ROUGE/CIDEr/hallucination diagnostics) and an experiments runner producing `experiments/*.json` and `experiments/summary.json`.

**Key runs and results**
- Small smoke test (10 samples) saved to `experiments/rag_driver_test_10.json`.
- Observed behavior: retrieval included in prompts; generation length and fluency improved compared to prior terse outputs. Average output ~12.5 words; completion_rate 1.0.
- Summary metrics from a previous 50-sample run: BLEU ≈ 1.01, METEOR 0.0, ROUGE‑L ≈ 19.24, Hallucination rate ≈ 40% (20/50). These indicate modest lexical overlap and frequent hallucination-style issues.

**Error analysis: Hallucination vs Causal misattribution**
- Hallucination (invented facts): model asserts things not visible in frames (e.g., driver intent, legal allowances, vehicles not present). Example from `rag_driver_test_10.json`: "The car makes a right-hand turn because it is allowed by the traffic rules and regulations." — the claim of "allowed by traffic rules" is not visible evidence.
- Causal misattribution (observable object → wrong causal link): model sees an object or scene feature correctly (e.g., snow, puddle, parked truck, pedestrian) but assigns it as the cause of the action when the actual cause is different. Example pattern: frames show snow on the road and the model replies "The car slowed because of snow" when the ground appears clear and the car actually slowed for traffic. This is subtler than hallucination — model grounds in a visible cue but infers an incorrect causal relation.
- Why they differ: hallucination often results from vague prompt or model prior knowledge; causal misattribution arises when the model over-relies on single visual cues without reasoning about temporal or contextual relevance.

**Root causes identified**
- Prompt size & structure: large multi-line examples and verbose instructions cause small models to copy or default to plausible but unsupported causes.
- Retrieval quality: TF‑IDF returns lexical matches; useful for wording but not always semantically aligned with the target sample.
- Lack of explicit evidence conditioning: model isn't forced to extract visible evidence first; therefore it uses memory/priors to fill causal links.
- Decoding defaults: deterministic / shallow sampling with limited constraints can produce either terse outputs or plausible-sounding but unsupported facts.

**Mitigations applied (fast, low-cost)**
- Compact demo format: one-line examples (RAG-driver style) to reduce token load and encourage demonstration-style in-context learning.
- `--oracle-retrieval` diagnostic: filter retrieved examples to same normalized action to measure upper bound benefit.
- Candidate reranking: TF‑IDF similarity between generated candidates and retrieved justifications to bias towards exemplars when appropriate.
- `--auto-retry`: lightweight retry that prepends a strict instruction "Use only visible facts... Answer in one short sentence (<=12 words)." when output fails simple validations (cheap and fast).

**Recommended next steps (fast → moderate → optional)**
1. Fast (apply immediately):
   - Run experiments with `--prompt-style rag_driver --retrieval-k 1 --auto-retry --max-new-tokens 40 --image-scale 0.5 --target-frames 2` to reduce prompt size and generation length. Use `--reasoning-mode hidden_evidence` for a two-pass flow where feasible.
2. Moderate (coding, short time):
   - Implement hidden-evidence two-pass in evaluations: extract visible evidence bullets then generate final justification conditioned on evidence + demos. This reduces hallucination and causal misattribution.
   - Add a cheap semantic filter for retrieved examples: require minimal content overlap with the action label (already available via `--oracle-retrieval`) to prefer relevant demos.
3. Optional (longer work):
   - Replace or augment TF‑IDF with a small dense encoder (all-MiniLM) to improve semantic retrieval quality. Build index offline; use nearest-neighbor search at query time.
   - Train or fine-tune a small verifier model (or use a lightweight heuristics-based verifier) to flag causal mismatches between extracted evidence and generated causes.

**Concrete CLI examples**
- Fast lightweight RAG (recommended short test):
```bash
source deepseek-env/bin/activate
python deepseek_on_BDDX/run_justification_inference.py \
  --dataset-json deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json \
  --output-json experiments/light_rag_test_10.json \
  --use-retrieval --retrieval-host http://127.0.0.1:8000 \
  --retrieval-k 1 --prompt-style rag_driver --auto-retry \
  --max-videos 10 --max-new-tokens 40 --image-scale 0.5 --target-frames 2
```

**Evaluation checklist**
- For each experiment variant produce per-sample fields: `prompt_used`, `generated_justification`, `evidence` (if hidden evidence enabled), and a binary `copied_from_retrieval` flag (>=0.9 lexical overlap) to analyze whether retrieval helped or encouraged copying.
- Run A/B (zero-shot vs RAG vs oracle) on the same seed and benchmark split.

**Files changed / created in this work**
- `deepseek_on_BDDX/retrieval.py`, `deepseek_on_BDDX/index_bddx.py` — TF‑IDF index and loader.
- `deepseek_on_BDDX/retriever_server.py`, `deepseek_on_BDDX/retrieval_client.py` — retriever HTTP service and client.
- `deepseek_on_BDDX/prompt_builder.py` — RAG-driver compact prompts.
- `deepseek_on_BDDX/run_justification_inference.py` — retrieval flags, reranker, auto-retry, normalization and scoring.
- `experiments/rag_driver_test_10.json`, `experiments/test_retrieval_2.json`, `experiments/summary.json` — experiment outputs and summary metrics.

**Concluding note (expert take)**
For lightweight models the low-friction interventions (compact one-line demos, single best example, strict short-answer instruction, short max tokens, auto-retry, and optional hidden-evidence pass) produce the largest practical improvements per engineering hour. Replacing TF‑IDF with a small dense retriever is the highest-impact next step if you want stronger semantic alignment across retrieved examples.

If you want, I will:
- (A) run the recommended fast CLI (`light_rag_test_10.json`) now and report per-sample diagnostics, or
- (B) implement the hidden-evidence two-pass wiring and re-run 10 samples, or
- (C) add a small `copied_from_retrieval` diagnostic to the runner and re-run the 10-sample test.

Select one and I'll proceed.
