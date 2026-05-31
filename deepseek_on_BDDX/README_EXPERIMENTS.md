Quick steps to run retrieval-augmented experiments on this repository

This project uses a local virtual environment at `/home/ghayth/DeepSeek-VL/deepseek-env`. If you already activated it, skip to step 2.

1. Activate the project's virtualenv and install extra NLP deps:

```bash
source /home/ghayth/DeepSeek-VL/deepseek-env/bin/activate
pip install -r requirements.txt
# download small NLTK resources used by METEOR
python -c "import nltk; nltk.download('wordnet'); nltk.download('punkt')"
```

2. Build the TF-IDF index (one-time). This writes `deepseek_on_BDDX/bddx_examples_index.joblib`:

```bash
python deepseek_on_BDDX/index_bddx.py \
	--dataset-json deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json \
	--output-index deepseek_on_BDDX/bddx_examples_index.joblib
```

3. Start the retriever service (optional). Two options:

- Using docker compose (if you prefer the containerized retriever + Redis stack). If you use a dev compose file and env, run:

```bash
# from repo root
docker compose -f docker-compose.dev.yml --env-file .env.dev up -d
```

- Or run the FastAPI server directly from your env (no Docker):

```bash
cd deepseek_on_BDDX
uvicorn retriever_server:app --host 0.0.0.0 --port 8000
```

When running the server directly, it expects the index at `/app/bddx_examples_index.joblib` inside the container, but locally it will load `deepseek_on_BDDX/bddx_examples_index.joblib` (the default `RETRIEVAL_INDEX`).

4. Run the experiments (this calls the main inference script multiple times). Example runs 50 samples:

```bash
python deepseek_on_BDDX/run_experiments.py \
	--dataset-json deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json \
	--samples 50 \
	--output-dir experiments
```

Notes and options:
- If you started the retriever server, pass `--retrieval-host http://localhost:8000` to `run_justification_inference.py` or set in the `run_experiments` variants.
- If you want to include retrieved examples without the service, use `--use-retrieval --retrieval-index deepseek_on_BDDX/bddx_examples_index.joblib --retrieval-k N`.
- The experiments runner writes per-variant JSON outputs into the `experiments` folder and `experiments/summary.json` with evaluation metrics.
- Running the inference script will load the DeepSeek-VL model and is GPU/VRAM dependent — expect long runtimes and possible OOM retries. Use `--memory-profile` and `--oom-retry` flags as needed.

5. Troubleshooting
- If you see import errors for evaluation packages, ensure `sacrebleu`, `nltk`, and `rouge-score` are installed in the activated env (they were added to `requirements.txt`).
- To rebuild the index with a different subset or settings, run `index_bddx.py` again with a new `--output-index` path.

Results
- After experiments complete, open `experiments/summary.json` for aggregated BLEU/METEOR/ROUGE-L and a simple hallucination diagnostic. Each variant JSON contains per-sample outputs for manual review.
