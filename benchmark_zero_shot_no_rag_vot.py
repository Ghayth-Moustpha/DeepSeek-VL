import json
import csv
import torch
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from torch.utils.data import DataLoader
from bddx_mcq import BDDXMCQDataset
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper

# ------------------------------
# Configuration
# ------------------------------
model_path = "deepseek-ai/deepseek-vl-1.3b-chat"
data_dir = "dataset/bdd_x_mcq"
num_samples_to_test = 200 
num_workers = 0
output_json = "results_pair_voting.json"
output_csv = "results_pair_voting.csv"
output_metrics = "metrics_pair_voting.json"
seed = 42

# Frame pairs (indices of two frames from the 4 available)
frame_pairs = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]

random.seed(seed)
torch.manual_seed(seed)

# ------------------------------
# Load dataset
# ------------------------------
print("=" * 80)
print("📂 LOADING DATASET")
print("=" * 80)
dataset = BDDXMCQDataset(data_dir=data_dir)
print(f"✅ Total samples: {len(dataset)}")

if num_samples_to_test and num_samples_to_test < len(dataset):
    indices = random.sample(range(len(dataset)), num_samples_to_test)
    dataset = torch.utils.data.Subset(dataset, indices)
    print(f"🎲 Using random subset of {len(dataset)} samples")
else:
    print(f"📦 Using full dataset ({len(dataset)} samples)")

dataloader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=num_workers,
    collate_fn=lambda batch: batch[0],
)

# ------------------------------
# Load model
# ------------------------------
print("\n🤖 Loading DeepSeek-VL model...")
vl_wrapper = DeepSeekVLWrapper(
    model_path=model_path,
    device_map="auto",
    offload_folder="./offload",
    offload_state_dict=True,
    max_memory={0: "5.6GB", "cpu": "16GB"},
    image_scale=1,
    memory_profile="low_vram",
)
print("✅ Model loaded.\n")

# ------------------------------
# Metrics accumulators
# ------------------------------
results = []
final_correct_count = 0
skipped_count = 0
all_pair_latencies = []            # list of per‑pair latencies
sample_latencies = []              # total latency per sample (sum over pairs)
answer_counter = Counter()         # distribution of final model answers (justification text, not letter)
action_stats = defaultdict(lambda: {"correct": 0, "total": 0})
vote_unanimous = 0                 # samples where all 6 pairs agreed
vote_majority = 0                  # samples where majority (>3) agreed but not unanimous

# ------------------------------
# Evaluation loop with per‑pair randomisation and justification voting
# ------------------------------
print("=" * 80)
print(f"🚀 STARTING EVALUATION – {len(frame_pairs)} frame pairs per sample, voting on justification text")
print("=" * 80)

for batch_idx, sample in enumerate(dataloader):
    video_id = sample["video_id"]
    all_frame_paths = sample["frame_paths"]          # list of 4 absolute paths
    action = sample["action"]
    original_options = sample["options"]
    original_correct_index = sample["correct_index"]

    # --- Validate we have 4 frames ---
    if len(all_frame_paths) != 4:
        print(f"⚠️ SKIPPED [{batch_idx+1}/{len(dataloader)}] {video_id} -> only {len(all_frame_paths)} frames, need 4")
        skipped_count += 1
        results.append({"video_id": video_id, "action": action, "error": f"insufficient frames {len(all_frame_paths)}"})
        continue

    # --- Option validation ---
    if len(original_options) != 4:
        print(f"⚠️ SKIPPED [{batch_idx+1}/{len(dataloader)}] {video_id} -> options length {len(original_options)}")
        skipped_count += 1
        results.append({"video_id": video_id, "action": action, "error": f"options length {len(original_options)}"})
        continue

    correct_justification = original_options[original_correct_index]
    sample_start_time = time.time()
    pair_justifications = []
    pair_details = []
    pair_latencies = []

    # --- Evaluate each frame pair with fresh randomisation ---
    for (i, j) in frame_pairs:
        selected_paths = [all_frame_paths[i], all_frame_paths[j]]
        placeholders = "<image_placeholder> <image_placeholder>"

        # Randomise options for this specific pair
        shuffled = list(enumerate(original_options))
        random.shuffle(shuffled)
        options_text = [opt for idx, opt in shuffled]
        letter_to_just = {chr(65 + k): opt for k, opt in enumerate(options_text)}

        prompt = f"""{action}
                   {placeholders}
                    A. {options_text[0]}
                    B. {options_text[1]}
                    C. {options_text[2]}
                    D. {options_text[3]}
                   """

        conversation = [
            {"role": "User", "content": prompt, "images": selected_paths},
            {"role": "Assistant", "content": ""},
        ]

        try:
            start_time = time.time()
            payload = vl_wrapper.generate(
                conversation=conversation,
                max_new_tokens=8,
                do_sample=False,
                temperature=0.0,
                use_cache=True,
            )
            end_time = time.time()
            pair_latency = end_time - start_time
            pair_latencies.append(pair_latency)
            all_pair_latencies.append(pair_latency)

            raw_answer = payload["text"].strip()
            answer = raw_answer.upper()
            model_letter = None
            for ch in answer:
                if ch in 'ABCD':
                    model_letter = ch
                    break
            if model_letter is None:
                model_letter = answer[:1].upper() if answer else 'A'
                if model_letter not in 'ABCD':
                    model_letter = 'A'

            chosen_justification = letter_to_just[model_letter]
            pair_justifications.append(chosen_justification)
            pair_details.append({
                "pair": f"{i}{j}",
                "chosen_letter": model_letter,
                "chosen_justification": chosen_justification,
                "raw_output": raw_answer,
                "latency_sec": pair_latency,
            })
            print(f"   Pair {i}{j}: model answered {model_letter} -> '{chosen_justification[:30]}...' ({pair_latency:.2f}s)")

        except Exception as e:
            print(f"💥 ERROR on {video_id} pair {i}{j}: {e}")
            pair_details.append({"pair": f"{i}{j}", "error": str(e)})
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    sample_latency = sum(pair_latencies) if pair_latencies else 0
    sample_latencies.append(sample_latency)

    # --- Combine predictions via majority vote on justification text ---
    valid_justifications = [j for j in pair_justifications if j is not None]
    if not valid_justifications:
        print(f"⚠️ No valid predictions for {video_id}, skipping.")
        skipped_count += 1
        results.append({"video_id": video_id, "action": action, "error": "no valid predictions"})
        continue

    vote_counter = Counter(valid_justifications)
    most_common = vote_counter.most_common(1)[0]
    final_justification = most_common[0]
    vote_count = most_common[1]
    is_correct = (final_justification == correct_justification)

    # Update vote unanimity / majority stats
    if vote_count == len(valid_justifications):
        vote_unanimous += 1
    elif vote_count >= len(valid_justifications) // 2 + 1:
        vote_majority += 1

    if is_correct:
        final_correct_count += 1

    # Update per‑action stats
    action_stats[action]["total"] += 1
    if is_correct:
        action_stats[action]["correct"] += 1

    # Update answer distribution (final justification text, not letter)
    answer_counter[final_justification] += 1

    # --- Store detailed results ---
    results.append({
        "video_id": video_id,
        "action": action,
        "ground_truth_justification": correct_justification,
        "final_justification": final_justification,
        "vote_count": vote_count,
        "total_valid_pairs": len(valid_justifications),
        "is_correct": is_correct,
        "pair_details": pair_details,
        "original_options": original_options,
        "original_correct_index": original_correct_index,
        "all_frame_paths": all_frame_paths,
        "sample_latency_sec": sample_latency,
    })

    print(f"{'✅' if is_correct else '❌'} [{batch_idx+1:3d}/{len(dataloader)}] {video_id[:20]:20} | "
          f"Final: '{final_justification[:30]}...' (vote {vote_count}/{len(valid_justifications)}) | "
          f"Correct: {correct_justification[:30]}... | ⏱️ {sample_latency:.2f}s")

# ------------------------------
# Final statistics
# ------------------------------
total_evaluated = len(results)
if total_evaluated == 0:
    print("No samples evaluated. Exiting.")
    exit(1)

accuracy = (final_correct_count / total_evaluated * 100)

# Latency stats
avg_pair_latency = sum(all_pair_latencies) / len(all_pair_latencies) if all_pair_latencies else 0
std_pair_latency = (sum((l - avg_pair_latency)**2 for l in all_pair_latencies) / len(all_pair_latencies))**0.5 if len(all_pair_latencies) > 1 else 0
avg_sample_latency = sum(sample_latencies) / len(sample_latencies) if sample_latencies else 0
std_sample_latency = (sum((l - avg_sample_latency)**2 for l in sample_latencies) / len(sample_latencies))**0.5 if len(sample_latencies) > 1 else 0

# Per‑action accuracy
action_acc = {}
for act, stats in action_stats.items():
    if stats["total"] > 0:
        action_acc[act] = (stats["correct"] / stats["total"]) * 100

# Answer distribution (most common justifications)
most_common_answers = answer_counter.most_common(10)

print("\n" + "=" * 80)
print("🎯 FINAL RESULTS (majority vote on justification text over frame pairs)")
print("=" * 80)
print(f"Total samples evaluated            : {total_evaluated}")
print(f"Samples skipped                    : {skipped_count}")
print(f"Final correct predictions          : {final_correct_count}")
print(f"Accuracy (majority vote)           : {accuracy:.2f}%")
print(f"Random baseline                    : 25.00%")
print(f"Improvement over random            : {accuracy - 25:.2f}%")
print(f"\n⏱️  Latency (seconds):")
print(f"   Average per pair                : {avg_pair_latency:.3f}s ± {std_pair_latency:.3f}")
print(f"   Average per sample (6 pairs)    : {avg_sample_latency:.3f}s ± {std_sample_latency:.3f}")
print(f"   Total time for all pairs        : {sum(all_pair_latencies):.2f}s")
print(f"\n📊 Voting agreement:")
print(f"   Unanimous (all 6 pairs agreed)  : {vote_unanimous} ({vote_unanimous/total_evaluated*100:.1f}%)")
print(f"   Majority (>3 pairs agreed)      : {vote_majority} ({vote_majority/total_evaluated*100:.1f}%)")
print(f"\n📋 Per‑action accuracy (top 10):")
sorted_actions = sorted(action_acc.items(), key=lambda x: x[1], reverse=True)[:10]
for act, acc in sorted_actions:
    total = action_stats[act]["total"]
    print(f"   {act[:40]:40} : {acc:.1f}% ({action_stats[act]['correct']}/{total})")
print(f"\n📊 Most frequent final justifications (top 10):")
for just, count in most_common_answers:
    print(f"   '{just[:50]}...' : {count} times ({count/total_evaluated*100:.1f}%)")
print("=" * 80)

# Save JSON results
with open(output_json, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# Save CSV summary
with open(output_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "action", "final_justification", "ground_truth",
                     "is_correct", "vote_count", "total_pairs", "sample_latency_sec"])
    for r in results:
        writer.writerow([
            r.get("video_id", ""),
            r.get("action", ""),
            r.get("final_justification", ""),
            r.get("ground_truth_justification", ""),
            r.get("is_correct", False),
            r.get("vote_count", 0),
            r.get("total_valid_pairs", 0),
            r.get("sample_latency_sec", 0.0),
        ])

# Save metrics JSON
metrics = {
    "total_evaluated": total_evaluated,
    "skipped": skipped_count,
    "correct": final_correct_count,
    "accuracy_percent": accuracy,
    "random_baseline": 25.0,
    "improvement_over_random": accuracy - 25.0,
    "latency": {
        "average_pair_seconds": avg_pair_latency,
        "std_pair_seconds": std_pair_latency,
        "average_sample_seconds": avg_sample_latency,
        "std_sample_seconds": std_sample_latency,
        "total_seconds": sum(all_pair_latencies),
    },
    "voting_agreement": {
        "unanimous_count": vote_unanimous,
        "unanimous_percent": vote_unanimous / total_evaluated * 100,
        "majority_count": vote_majority,
        "majority_percent": vote_majority / total_evaluated * 100,
    },
    "per_action_accuracy_percent": action_acc,
    "most_common_final_justifications": [
        {"justification": just, "count": count, "percent": count / total_evaluated * 100}
        for just, count in most_common_answers
    ],
}
with open(output_metrics, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2, ensure_ascii=False)

print(f"\n📁 Detailed results saved to {output_json}")
print(f"📁 CSV summary saved to {output_csv}")
print(f"📁 Metrics JSON saved to {output_metrics}")