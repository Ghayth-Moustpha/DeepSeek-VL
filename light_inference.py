import json
import csv
import random
import torch
from tqdm import tqdm
from pathlib import Path

from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper

# For evaluation
from rouge_score import rouge_scorer
from bert_score import score as bert_score

# ------------------------------
# Configuration
# ------------------------------
CONFIG = {
    "model_path": "deepseek-ai/deepseek-vl-1.3b-chat",
    "num_videos_to_test": 50,           # Increase for real benchmark
    "num_of_frames_to_use": 4,
    "random_seed": 42,
    "max_new_tokens": 150,
    "output_dir": "benchmark_results",
    "output_json": "bddx_justification_benchmark.json",
    "output_csv": "bddx_justification_benchmark.csv",
    "image_scale": 1,
    "memory_profile": "low_vram",
}

# Create output directory
Path(CONFIG["output_dir"]).mkdir(parents=True, exist_ok=True)


# ------------------------------
# Setup
# ------------------------------
random.seed(CONFIG["random_seed"])
torch.manual_seed(CONFIG["random_seed"])

print("🚀 Starting BDDX Justification Benchmark")
print(f"   Model: {CONFIG['model_path']}")
print(f"   Frames per video: {CONFIG['num_of_frames_to_use']} (random)")
print(f"   Videos to test: {CONFIG['num_videos_to_test']}\n")

# Load dataset
bddx_reader = BDDXFramesReader("deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")

# Load model
vl_wrapper = DeepSeekVLWrapper(
    model_path=CONFIG["model_path"],
    device_map="auto",
    offload_folder="./offload",
    offload_state_dict=True,
    max_memory={0: "6GB", "cpu": "16GB"},
    image_scale=CONFIG["image_scale"],
    memory_profile=CONFIG["memory_profile"],
)

# Initialize scorers
rouge_scorer_obj = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

results = []

# ------------------------------
# Main Benchmark Loop
# ------------------------------
for idx, (video_id, video_data) in enumerate(tqdm(bddx_reader, total=CONFIG["num_videos_to_test"])):
    if idx >= CONFIG["num_videos_to_test"]:
        break

    action = video_data["action"]
    gt_justification = video_data["justification"]

    # Randomly sample frames
    all_frames = video_data["frames"]
    if len(all_frames) < CONFIG["num_of_frames_to_use"]:
        selected_frames = all_frames
    else:
        selected_frames = random.sample(all_frames, CONFIG["num_of_frames_to_use"])

    # Improved prompt
    placeholders = " ".join(["<image_placeholder>"] * len(selected_frames))
    
    conversation = [
        {
            "role": "User",
            "content": f"""You are an expert driving assistant. Analyze the provided driving scene images.

{placeholders}

Action: {action}

Provide a clear, concise, and natural justification for why this action was taken.
Focus on the key visual cues and traffic context.""",
            "images": selected_frames,
        },
        {"role": "Assistant", "content": ""},
    ]

    try:
        payload = vl_wrapper.generate(
            conversation=conversation,
            max_new_tokens=CONFIG["max_new_tokens"],
            do_sample=False,
            temperature=0.0,
            use_cache=True,
        )
        
        model_justification = payload["text"].strip()

        # Compute metrics
        rouge_scores = rouge_scorer_obj.score(gt_justification, model_justification)
        P, R, F1 = bert_score([model_justification], [gt_justification], lang="en", verbose=False)

        result = {
            "video_id": video_id,
            "action": action,
            "ground_truth_justification": gt_justification,
            "model_justification": model_justification,
            "metrics": {
                "rouge1_f": round(rouge_scores['rouge1'].fmeasure, 4),
                "rouge2_f": round(rouge_scores['rouge2'].fmeasure, 4),
                "rougeL_f": round(rouge_scores['rougeL'].fmeasure, 4),
                "bertscore_f1": round(F1.mean().item(), 4),
            }
        }

        results.append(result)

        # Progress
        if (idx + 1) % 5 == 0 or idx == 0:
            print(f"✅ [{idx+1:3d}/{CONFIG['num_videos_to_test']}] {video_id[:12]:12} | "
                  f"R-L: {result['metrics']['rougeL_f']:.3f} | "
                  f"BERT: {result['metrics']['bertscore_f1']:.3f}")

    except Exception as e:
        print(f"❌ Error on {video_id}: {e}")
        results.append({
            "video_id": video_id,
            "action": action,
            "error": str(e),
            "ground_truth_justification": gt_justification
        })

    # Memory cleanup
    if torch.cuda.is_available() and (idx + 1) % 8 == 0:
        torch.cuda.empty_cache()

# ------------------------------
# Save Results + Summary
# ------------------------------
output_json_path = Path(CONFIG["output_dir"]) / CONFIG["output_json"]
output_csv_path = Path(CONFIG["output_dir"]) / CONFIG["output_csv"]

with open(output_json_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# CSV
with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "video_id", "action", "model_justification", 
        "ground_truth_justification", "rouge1_f", "rouge2_f", "rougeL_f", "bertscore_f1"
    ])
    for r in results:
        metrics = r.get("metrics", {})
        writer.writerow([
            r["video_id"],
            r.get("action", ""),
            r.get("model_justification", ""),
            r.get("ground_truth_justification", ""),
            metrics.get("rouge1_f", ""),
            metrics.get("rouge2_f", ""),
            metrics.get("rougeL_f", ""),
            metrics.get("bertscore_f1", "")
        ])

# Final Summary
if results and "metrics" in results[0]:
    avg_rougeL = sum(r["metrics"]["rougeL_f"] for r in results if "metrics" in r) / len(results)
    avg_bert = sum(r["metrics"]["bertscore_f1"] for r in results if "metrics" in r) / len(results)
    
    print("\n" + "="*60)
    print("🎯 BENCHMARK SUMMARY")
    print("="*60)
    print(f"Total videos evaluated : {len(results)}")
    print(f"Average ROUGE-L        : {avg_rougeL:.4f}")
    print(f"Average BERTScore F1   : {avg_bert:.4f}")
    print(f"Results saved to       : {CONFIG['output_dir']}/")
    print("="*60)

print("\n✅ Benchmark completed successfully!")