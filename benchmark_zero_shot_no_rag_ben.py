import json
import csv
import torch
import random
import time
from collections import defaultdict, Counter
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from bddx_mcq import BDDXMCQDataset
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper

# ------------------------------
# Configuration
# ------------------------------
model_path = "deepseek-ai/deepseek-vl-1.3b-chat"
data_dir = "dataset/bdd_x_mcq"
num_samples_to_test = 50          # None = full dataset, or set to e.g., 500
num_frames = 4
num_workers = 0
output_json = "results_full_benchmark.json"
output_csv = "results_full_benchmark.csv"
checkpoint_file = "checkpoint_full_benchmark.json"
seed = 42
randomize_options = True
save_checkpoint_every = 50         # save intermediate results every N samples

random.seed(seed)
torch.manual_seed(seed)

# ------------------------------
# Load dataset
# ------------------------------
print("=" * 80)
print("📂 LOADING DATASET")
print("=" * 80)
dataset = BDDXMCQDataset(data_dir=data_dir)
print(f"✅ Total samples in dataset: {len(dataset)}")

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
# Resume from checkpoint if exists
# ------------------------------
start_idx = 0
results = []
if Path(checkpoint_file).exists():
    with open(checkpoint_file, "r") as f:
        checkpoint = json.load(f)
        start_idx = checkpoint["last_idx"] + 1
        results = checkpoint["results"]
        print(f"🔄 Resuming from sample {start_idx} (already processed {len(results)} samples)")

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
correct_count = 0
skipped_count = 0
total_latency = 0.0
latencies = []
answer_counter = Counter()
action_stats = defaultdict(lambda: {"correct": 0, "total": 0})

# Re‑accumulate from already processed results
for r in results:
    if "is_correct" in r:
        correct_count += 1 if r["is_correct"] else 0
        answer_counter[r["model_answer"]] += 1
        action = r["action"]
        action_stats[action]["total"] += 1
        action_stats[action]["correct"] += 1 if r["is_correct"] else 0
    if "latency_sec" in r:
        latencies.append(r["latency_sec"])
        total_latency += r["latency_sec"]

# ------------------------------
# Evaluation loop
# ------------------------------
print("=" * 80)
print(f"🚀 STARTING EVALUATION (using {num_frames} frame(s) per sample, options shuffled={randomize_options})")
print("=" * 80)

for batch_idx, sample in enumerate(tqdm(dataloader, desc="Evaluating", initial=start_idx, total=len(dataloader))):
    if batch_idx < start_idx:
        continue

    video_id = sample["video_id"]
    all_frame_paths = sample["frame_paths"]
    action = sample["action"]
    original_options = sample["options"]
    original_correct_index = sample["correct_index"]

    # --- Frame validation ---
    if len(all_frame_paths) < num_frames:
        print(f"\n⚠️ SKIPPED [{batch_idx+1}/{len(dataloader)}] {video_id} -> only {len(all_frame_paths)} frames")
        skipped_count += 1
        results.append({"video_id": video_id, "action": action, "error": f"insufficient frames {len(all_frame_paths)}"})
        continue

    # --- Option validation ---
    if len(original_options) != 4:
        print(f"\n⚠️ SKIPPED [{batch_idx+1}/{len(dataloader)}] {video_id} -> options length {len(original_options)}")
        skipped_count += 1
        results.append({"video_id": video_id, "action": action, "error": f"options length {len(original_options)}"})
        continue

    correct_justification = original_options[original_correct_index]

    # --- Randomize options ---
    if randomize_options:
        shuffled = list(enumerate(original_options))
        random.shuffle(shuffled)
        options = [opt for idx, opt in shuffled]
        new_correct_index = [i for i, (orig_idx, opt) in enumerate(shuffled) if opt == correct_justification][0]
        correct_letter = chr(65 + new_correct_index)
    else:
        options = original_options
        correct_letter = chr(65 + original_correct_index)

    frame_paths = all_frame_paths[:num_frames]
    placeholders = " ".join(["<image_placeholder>"] * num_frames)
    prompt = f"""
        {action}
        {placeholders}
        A. {options[0]}
        B. {options[1]}
        C. {options[2]}
        D. {options[3]}
        """
    conversation = [
        {"role": "User", "content": prompt, "images": frame_paths},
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
        latency = time.time() - start_time
        latencies.append(latency)
        total_latency += latency

        raw_answer = payload["text"].strip()
        answer = raw_answer.upper()
        if 'A' in answer:
            model_choice = 'A'
        elif 'B' in answer:
            model_choice = 'B'
        elif 'C' in answer:
            model_choice = 'C'
        elif 'D' in answer:
            model_choice = 'D'
        else:
            model_choice = raw_answer[:1].upper()

        is_correct = (model_choice == correct_letter)
        if is_correct:
            correct_count += 1
        answer_counter[model_choice] += 1
        action_stats[action]["total"] += 1
        if is_correct:
            action_stats[action]["correct"] += 1

        result_entry = {
            "video_id": video_id,
            "action": action,
            "ground_truth_justification": correct_justification,
            "model_answer": model_choice,
            "correct_letter": correct_letter,
            "is_correct": is_correct,
            "raw_output": raw_answer,
            "options_shown": options,
            "original_options": original_options,
            "original_correct_index": original_correct_index,
            "frames_used": frame_paths,
            "latency_sec": latency,
        }
        results.append(result_entry)

        # Optional: print status every 100 samples
        if (batch_idx + 1) % 10 == 0:
            current_acc = correct_count / (batch_idx + 1 - skipped_count) * 100 if (batch_idx + 1 - skipped_count) > 0 else 0
            tqdm.write(f"Progress: {batch_idx+1}/{len(dataloader)} | Acc: {current_acc:.1f}% | Avg lat: {total_latency/len(latencies):.2f}s")

    except Exception as e:
        print(f"\n💥 ERROR on {video_id}: {e}")
        results.append({"video_id": video_id, "action": action, "error": str(e)})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- Save checkpoint ---
    if (batch_idx + 1) % save_checkpoint_every == 0 or (batch_idx + 1) == len(dataloader):
        checkpoint_data = {
            "last_idx": batch_idx,
            "results": results,
        }
        with open(checkpoint_file, "w") as f:
            json.dump(checkpoint_data, f, indent=2)
        tqdm.write(f"💾 Checkpoint saved at sample {batch_idx+1}")

# ------------------------------
# Final statistics
# ------------------------------
total_processed = len(results) - skipped_count
accuracy = (correct_count / total_processed * 100) if total_processed > 0 else 0
avg_latency = total_latency / len(latencies) if latencies else 0
std_latency = (sum((l - avg_latency)**2 for l in latencies) / len(latencies))**0.5 if len(latencies) > 1 else 0

print("\n" + "=" * 80)
print("🎯 FINAL RESULTS (Full Dataset Benchmark)")
print("=" * 80)
print(f"Total samples in dataloader        : {len(dataloader)}")
print(f"Samples skipped                    : {skipped_count}")
print(f"Samples evaluated                  : {total_processed}")
print(f"Correct predictions                : {correct_count}")
print(f"Accuracy                           : {accuracy:.2f}%")
print(f"Random baseline                    : 25.00%")
print(f"Improvement over random            : {accuracy - 25:.2f}%")
print(f"\n⏱️  Latency (seconds per sample):")
print(f"   Average                          : {avg_latency:.3f} ± {std_latency:.3f}")
print(f"   Total time                       : {total_latency:.2f}s")
print(f"\n📊 Answer distribution (bias):")
total_answers = sum(answer_counter.values())
for letter in "ABCD":
    cnt = answer_counter[letter]
    pct = (cnt / total_answers * 100) if total_answers else 0
    print(f"   {letter} : {pct:.1f}% ({cnt}/{total_answers})")

print(f"\n📋 Per‑action accuracy (top 15 by samples):")
# Sort by number of samples
sorted_actions = sorted(action_stats.items(), key=lambda x: x[1]["total"], reverse=True)[:15]
for act, stats in sorted_actions:
    acc = (stats["correct"] / stats["total"]) * 100 if stats["total"] > 0 else 0
    print(f"   {act[:45]:45} : {acc:.1f}% ({stats['correct']}/{stats['total']})")
print("=" * 80)

# Save final results
with open(output_json, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

with open(output_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "action", "model_answer", "correct_letter",
                     "is_correct", "ground_truth_justification", "raw_output", "latency_sec"])
    for r in results:
        writer.writerow([
            r.get("video_id", ""),
            r.get("action", ""),
            r.get("model_answer", ""),
            r.get("correct_letter", ""),
            r.get("is_correct", False),
            r.get("ground_truth_justification", ""),
            r.get("raw_output", ""),
            r.get("latency_sec", 0.0),
        ])

# Optionally remove checkpoint after successful completion
if Path(checkpoint_file).exists():
    Path(checkpoint_file).unlink()
    print("🗑️  Checkpoint file removed (benchmark complete).")

print(f"\n📁 Results saved to {output_json} and {output_csv}")