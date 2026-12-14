import json
import csv
import re
import torch
import numpy as np
import logging
import argparse
import os
import time
from datetime import datetime
from pathlib import Path

from sentence_transformers import SentenceTransformer
from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper

# =====================================================
# Configuration
# =====================================================
DEFAULT_MODEL_PATH = "deepseek-ai/deepseek-vl-1.3b-chat"
DEFAULT_NUM_VIDEOS = 16390
DEFAULT_NUM_FRAMES = 4
DEFAULT_NUM_CHOICES = 4
DEFAULT_RAG_TOP_K = 3
DEFAULT_BATCH_SIZE = 1000
DEFAULT_OUTPUT_DIR = "experiment_output"
DEFAULT_SEED = 42

# =====================================================
# Setup logging & reproducibility
# =====================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("experiment.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

np.random.seed(DEFAULT_SEED)
torch.manual_seed(DEFAULT_SEED)

# =====================================================
# Argument parsing
# =====================================================
parser = argparse.ArgumentParser(description="BDDX reasoning experiment with latency & full metrics")
parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH)
parser.add_argument("--num_videos", type=int, default=DEFAULT_NUM_VIDEOS)
parser.add_argument("--num_frames", type=int, default=DEFAULT_NUM_FRAMES)
parser.add_argument("--num_choices", type=int, default=DEFAULT_NUM_CHOICES,
                    help="Number of answer choices (including correct one)")
parser.add_argument("--rag_top_k", type=int, default=DEFAULT_RAG_TOP_K,
                    help="Number of retrieved examples for RAG")
parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
parser.add_argument("--resume", action="store_true", default=True, help="Resume from last checkpoint")
parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
args = parser.parse_args()

Path(args.output_dir).mkdir(parents=True, exist_ok=True)

CHECKPOINT_FILE = Path(args.output_dir) / "checkpoint.json"
FINAL_JSON = Path(args.output_dir) / "results.json"
FINAL_CSV = Path(args.output_dir) / "results.csv"
METRICS_FILE = Path(args.output_dir) / "metrics.json"
BATCH_METRICS_FILE = Path(args.output_dir) / "batch_metrics.json"

# =====================================================
# Dataset & Retrieval
# =====================================================
logger.info("Loading dataset and building retrieval index...")
bddx_reader = BDDXFramesReader("deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")

all_items = []
for vid, data in bddx_reader:
    all_items.append({
        "video_id": vid,
        "action": data["action"],
        "justification": data["justification"]
    })
bddx_reader = BDDXFramesReader("deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")

retrieval_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
retrieval_corpus = [f"Action: {item['action']} Justification: {item['justification']}" for item in all_items]
corpus_embeddings = retrieval_model.encode(retrieval_corpus, convert_to_numpy=True,
                                            normalize_embeddings=True, show_progress_bar=True)
logger.info("Retrieval index ready.")

def retrieve_similar_examples(action, current_idx, k=args.rag_top_k):
    query_embedding = retrieval_model.encode(action, convert_to_numpy=True, normalize_embeddings=True)
    similarities = corpus_embeddings @ query_embedding
    similarities[current_idx] = -1
    top_indices = similarities.argsort()[-k:][::-1]
    return [{"action": all_items[i]["action"], "justification": all_items[i]["justification"],
             "score": float(similarities[i])} for i in top_indices]

def sample_frames_temporally(frames, n_frames):
    if len(frames) <= n_frames:
        return frames
    indices = np.linspace(0, len(frames)-1, n_frames, dtype=int)
    return [frames[i] for i in indices]

# =====================================================
# GPU memory monitor
# =====================================================
def get_gpu_memory_usage():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        return {"allocated_gb": allocated, "reserved_gb": reserved}
    return None

# =====================================================
# Load DeepSeek-VL
# =====================================================
vl_wrapper = DeepSeekVLWrapper(
    model_path=args.model,
    device_map="auto",
    offload_folder="./offload",
    offload_state_dict=True,
    max_memory={0: "5.6GB", "cpu": "16GB"},
    image_scale=1,
    memory_profile="low_vram"
)

# =====================================================
# Resume or start fresh
# =====================================================
results = []
processed_count = 0
correct_count = 0
start_idx = 0
latency_list = []
batch_latencies = []
start_experiment_time = time.perf_counter()

if args.resume and CHECKPOINT_FILE.exists():
    logger.info(f"Resuming from checkpoint: {CHECKPOINT_FILE}")
    with open(CHECKPOINT_FILE, "r") as f:
        checkpoint = json.load(f)
    results = checkpoint["results"]
    processed_count = checkpoint["processed_count"]
    correct_count = checkpoint["correct_count"]
    latency_list = checkpoint.get("latency_list", [])
    start_idx = processed_count
    start_experiment_time = checkpoint.get("start_experiment_time", start_experiment_time)
    logger.info(f"Resumed: {processed_count} videos, {correct_count} correct, {len(latency_list)} latencies recorded.")
else:
    logger.info("Starting fresh experiment.")

batch_metrics = []
if BATCH_METRICS_FILE.exists() and args.resume:
    with open(BATCH_METRICS_FILE, "r") as f:
        batch_metrics = json.load(f)

# =====================================================
# Evaluation Loop with Latency & Metrics (modified logging)
# =====================================================
logger.info(f"Starting evaluation on {args.num_videos} videos (batch report every {args.batch_size} samples)")
logger.info("Progress will be shown every 100 samples.")

# Counter for progress every 100 samples
last_progress = 0

for idx, (video_id, video_data) in enumerate(bddx_reader):
    if idx >= args.num_videos:
        break
    if idx < start_idx:
        continue

    # ---- Prepare data ----
    current_idx = next((i for i, item in enumerate(all_items) if item["video_id"] == video_id), idx)
    frames = sample_frames_temporally(video_data["frames"], args.num_frames)
    action = video_data["action"]
    correct_justification = video_data["justification"]

    all_justifications = [item["justification"] for item in all_items]
    wrong_justifications = np.random.choice(
        [j for j in all_justifications if j != correct_justification],
        size=args.num_choices - 1, replace=False
    ).tolist()
    options = [correct_justification] + wrong_justifications
    np.random.shuffle(options)
    correct_letter = chr(65 + options.index(correct_justification))

    retrieved_examples = retrieve_similar_examples(action, current_idx, k=args.rag_top_k)
    example_text = "\n".join([f"\nExample {i+1}\nAction:\n{ex['action']}\nJustification:\n{ex['justification']}"
                              for i, ex in enumerate(retrieved_examples)])
    placeholders = " ".join(["<image_placeholder>"] * len(frames))

    prompt = f"""

Below are similar examples from the dataset:

{example_text}

Current Driver Action:
{action}

Driving Frames:
{placeholders}

Analyze the scene carefully.

Choose the most likely justification.

Options:
A. {options[0]}
B. {options[1]}
C. {options[2]}
D. {options[3]}


"""

    conversation = [{"role": "User", "content": prompt, "images": frames},
                    {"role": "Assistant", "content": ""}]

    # ---- Inference + latency measurement ----
    try:
        mem_before = get_gpu_memory_usage()
        inference_start = time.perf_counter()
        payload = vl_wrapper.generate(conversation=conversation, max_new_tokens=128,
                                      do_sample=False, temperature=0.0, use_cache=True)
        inference_time = time.perf_counter() - inference_start
        mem_after = get_gpu_memory_usage()

        raw_answer = payload["text"].strip()
        match = re.search(r"Answer:\s*([ABCD])", raw_answer, re.IGNORECASE)
        if match:
            model_choice = match.group(1).upper()
        else:
            letters = re.findall(r"\b([ABCD])\b", raw_answer.upper())
            model_choice = letters[-1] if letters else "UNKNOWN"

        is_correct = (model_choice == correct_letter)
        if is_correct:
            correct_count += 1

        results.append({
            "video_id": video_id,
            "action": action,
            "correct_letter": correct_letter,
            "model_answer": model_choice,
            "is_correct": is_correct,
            "ground_truth": correct_justification,
            "retrieved_examples": retrieved_examples,
            "raw_output": raw_answer,
            "inference_time_sec": inference_time,
            "gpu_memory_before_gb": mem_before,
            "gpu_memory_after_gb": mem_after
        })
        latency_list.append(inference_time)
        batch_latencies.append(inference_time)
        processed_count += 1

        # --- PROGRESS REPORT EVERY 100 SAMPLES ---
        if processed_count % 100 == 0 and processed_count > last_progress:
            last_progress = processed_count
            current_acc = (correct_count / processed_count) * 100 if processed_count > 0 else 0
            logger.info(f"Progress: {processed_count}/{args.num_videos} | Accuracy: {current_acc:.2f}% ({correct_count}/{processed_count})")

    except Exception as e:
        logger.error(f"Error processing {video_id}: {e}")
        results.append({"video_id": video_id, "error": str(e), "inference_time_sec": None})
        processed_count += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- BATCH REPORTING & CHECKPOINT (every 1000 samples) ----
    if processed_count % args.batch_size == 0 or processed_count == args.num_videos:
        batch_num = processed_count // args.batch_size
        batch_latencies_this = batch_latencies[-args.batch_size:] if len(batch_latencies) >= args.batch_size else batch_latencies
        avg_batch_latency = np.mean(batch_latencies_this) if batch_latencies_this else 0.0
        std_batch_latency = np.std(batch_latencies_this) if len(batch_latencies_this) > 1 else 0.0
        p95_latency = np.percentile(batch_latencies_this, 95) if batch_latencies_this else 0.0
        current_accuracy = (correct_count / len([r for r in results if "is_correct" in r]) * 100) if results else 0
        elapsed = time.perf_counter() - start_experiment_time
        throughput = processed_count / elapsed if elapsed > 0 else 0

        logger.info(f"\n{'='*60}")
        logger.info(f"BATCH {batch_num} REPORT (total {processed_count} videos)")
        logger.info(f"Accuracy        : {current_accuracy:.2f}% ({correct_count}/{processed_count})")
        logger.info(f"Avg latency     : {avg_batch_latency:.3f} ± {std_batch_latency:.3f} sec")
        logger.info(f"P95 latency     : {p95_latency:.3f} sec")
        logger.info(f"Throughput      : {throughput:.2f} videos/sec")
        logger.info(f"Elapsed time    : {elapsed/60:.2f} minutes")
        logger.info(f"{'='*60}\n")

        batch_metrics.append({
            "batch": batch_num,
            "processed_count": processed_count,
            "correct_count": correct_count,
            "accuracy_percent": current_accuracy,
            "avg_latency_sec": avg_batch_latency,
            "std_latency_sec": std_batch_latency,
            "p95_latency_sec": p95_latency,
            "throughput_vps": throughput,
            "elapsed_sec": elapsed,
            "timestamp": datetime.now().isoformat()
        })
        with open(BATCH_METRICS_FILE, "w") as f:
            json.dump(batch_metrics, f, indent=2)

        checkpoint = {
            "results": results,
            "processed_count": processed_count,
            "correct_count": correct_count,
            "latency_list": latency_list,
            "start_experiment_time": start_experiment_time,
            "last_batch": batch_num,
            "timestamp": datetime.now().isoformat()
        }
        temp_checkpoint = CHECKPOINT_FILE.with_suffix(".tmp")
        with open(temp_checkpoint, "w") as f:
            json.dump(checkpoint, f, indent=2)
        temp_checkpoint.replace(CHECKPOINT_FILE)

        temp_results = Path(args.output_dir) / f"results_batch_{batch_num}.json"
        with open(temp_results, "w") as f:
            json.dump(results, f, indent=2)

# =====================================================
# Final Metrics & Outputs (unchanged)
# =====================================================
valid_results = [r for r in results if "is_correct" in r]
total_correct = sum(1 for r in valid_results if r["is_correct"])
final_accuracy = (total_correct / len(valid_results) * 100) if valid_results else 0
total_time = time.perf_counter() - start_experiment_time
overall_throughput = processed_count / total_time if total_time > 0 else 0

valid_latencies = [r["inference_time_sec"] for r in results if "inference_time_sec" in r and r["inference_time_sec"] is not None]
avg_latency = np.mean(valid_latencies) if valid_latencies else 0.0
std_latency = np.std(valid_latencies) if len(valid_latencies) > 1 else 0.0
p95_latency = np.percentile(valid_latencies, 95) if valid_latencies else 0.0
p99_latency = np.percentile(valid_latencies, 99) if valid_latencies else 0.0

logger.info("\n" + "="*60)
logger.info("FINAL RESULTS")
logger.info("="*60)
logger.info(f"Total videos processed   : {len(valid_results)}")
logger.info(f"Correct predictions      : {total_correct}")
logger.info(f"Accuracy                 : {final_accuracy:.2f}%")
logger.info(f"Random baseline          : 25.00%")
logger.info(f"Gain over random         : {final_accuracy - 25:.2f}%")
logger.info("-"*40)
logger.info(f"Total experiment time    : {total_time/60:.2f} minutes")
logger.info(f"Overall throughput       : {overall_throughput:.2f} videos/sec")
logger.info(f"Average latency per video: {avg_latency:.3f} ± {std_latency:.3f} sec")
logger.info(f"P95 latency              : {p95_latency:.3f} sec")
logger.info(f"P99 latency              : {p99_latency:.3f} sec")
logger.info("="*60)

with open(FINAL_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

with open(FINAL_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "model_answer", "correct_letter", "is_correct", "inference_time_sec"])
    for r in results:
        writer.writerow([r.get("video_id"), r.get("model_answer"), r.get("correct_letter"),
                         r.get("is_correct"), r.get("inference_time_sec")])

metrics_summary = {
    "accuracy_percent": final_accuracy,
    "total_videos": len(valid_results),
    "correct_predictions": total_correct,
    "random_baseline": 25.0,
    "gain_percent": final_accuracy - 25.0,
    "total_experiment_time_sec": total_time,
    "overall_throughput_vps": overall_throughput,
    "avg_latency_sec": avg_latency,
    "std_latency_sec": std_latency,
    "p95_latency_sec": p95_latency,
    "p99_latency_sec": p99_latency,
    "batch_size": args.batch_size,
    "num_frames": args.num_frames,
    "num_choices": args.num_choices,
    "rag_top_k": args.rag_top_k,
    "model": args.model,
    "seed": args.seed,
    "timestamp": datetime.now().isoformat()
}
with open(METRICS_FILE, "w") as f:
    json.dump(metrics_summary, f, indent=2)

logger.info(f"Saved final results to {FINAL_JSON} and {FINAL_CSV}")
logger.info(f"Saved metrics summary to {METRICS_FILE}")
logger.info("Experiment completed successfully.")