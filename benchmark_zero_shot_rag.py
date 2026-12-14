import json
import csv
import torch
import random
from pathlib import Path
from torch.utils.data import DataLoader
from bddx_mcq import BDDXMCQDataset
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper

# ------------------------------
# Configuration
# ------------------------------
model_path = "deepseek-ai/deepseek-vl-1.3b-chat"
data_dir = "dataset/bdd_x_mcq"
num_samples_to_test = None
num_frames = 2
num_workers = 0
output_json = "results_zero_shot.json"
output_csv = "results_zero_shot.csv"
seed = 42
randomize_options = True          # ← shuffle the answer choices per sample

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
# Evaluation loop
# ------------------------------
results = []
correct_count = 0
skipped_count = 0

print("=" * 80)
print(f"🚀 STARTING EVALUATION (using {num_frames} frame(s) per sample, options shuffled={randomize_options})")
print("=" * 80)

for batch_idx, sample in enumerate(dataloader):
    video_id = sample["video_id"]
    all_frame_paths = sample["frame_paths"]      # list of absolute paths
    action = sample["action"]
    original_options = sample["options"]         # list of 4 strings
    original_correct_index = sample["correct_index"]

    # --- Frame selection ---
    if len(all_frame_paths) < num_frames:
        print(f"⚠️ SKIPPED [{batch_idx+1}/{len(dataloader)}] {video_id} -> only {len(all_frame_paths)} frames")
        skipped_count += 1
        results.append({"video_id": video_id, "action": action, "error": f"insufficient frames {len(all_frame_paths)}"})
        continue
    frame_paths = all_frame_paths[:num_frames]

    # --- Option validation ---
    if len(original_options) != 4:
        print(f"⚠️ SKIPPED [{batch_idx+1}/{len(dataloader)}] {video_id} -> options length {len(original_options)}")
        skipped_count += 1
        results.append({"video_id": video_id, "action": action, "error": f"options length {len(original_options)}"})
        continue

    # Get the correct justification text
    correct_justification = original_options[original_correct_index]

    # --- Randomize options (if enabled) ---
    if randomize_options:
        # Create a list of (option_text, original_index) and shuffle
        shuffled = list(enumerate(original_options))
        random.shuffle(shuffled)
        # New options order
        options = [opt for idx, opt in shuffled]
        # Find where the correct justification went
        new_correct_index = [i for i, (orig_idx, opt) in enumerate(shuffled) if opt == correct_justification][0]
        correct_letter = chr(65 + new_correct_index)
        # Also keep track of original mapping for logging (optional)
        original_mapping = {chr(65 + i): opt for i, opt in enumerate(original_options)}
    else:
        options = original_options
        new_correct_index = original_correct_index
        correct_letter = chr(65 + new_correct_index)
        original_mapping = None

    # --- Build prompt with placeholders ---
    placeholders = " ".join(["<image_placeholder>"] * num_frames)
    prompt = f""" Current Driver Action: {action} 
            Driving Frames: {placeholders}
            Choose the most likely justification.
            A. {options[0]}
            B. {options[1]}
            C. {options[2]}
            D. {options[3]}
            Reply with only the letter (A, B, C or D)."""
    conversation = [
        {"role": "User", "content": prompt, "images": frame_paths},
        {"role": "Assistant", "content": ""},
    ]

    try:
        payload = vl_wrapper.generate(
            conversation=conversation,
            max_new_tokens=8,
            do_sample=False,
            temperature=0.0,
            use_cache=True,
        )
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

        results.append({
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
        })

        print(f"{'✅' if is_correct else '❌'} [{batch_idx+1:3d}/{len(dataloader)}] {video_id[:20]:20} | "
              f"Model: {model_choice} | Correct: {correct_letter} | {correct_justification[:30]}...")

    except Exception as e:
        print(f"💥 ERROR on {video_id}: {e}")
        results.append({"video_id": video_id, "action": action, "error": str(e)})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# ------------------------------
# Final statistics
# ------------------------------
total_evaluated = len(results) - skipped_count
accuracy = (correct_count / total_evaluated * 100) if total_evaluated > 0 else 0

print("\n" + "=" * 80)
print("🎯 FINAL RESULTS")
print("=" * 80)
print(f"Total samples in dataloader        : {len(dataloader)}")
print(f"Samples skipped                    : {skipped_count}")
print(f"Samples evaluated                  : {total_evaluated}")
print(f"Correct predictions                : {correct_count}")
print(f"Accuracy (on evaluated samples)    : {accuracy:.2f}%")
print(f"Random baseline                    : 25.00%")
print(f"Improvement over random            : {accuracy - 25:.2f}%")
print("=" * 80)

# Save results
with open(output_json, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

with open(output_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "action", "model_answer", "correct_letter",
                     "is_correct", "ground_truth_justification", "raw_output"])
    for r in results:
        writer.writerow([
            r.get("video_id", ""),
            r.get("action", ""),
            r.get("model_answer", ""),
            r.get("correct_letter", ""),
            r.get("is_correct", False),
            r.get("ground_truth_justification", ""),
            r.get("raw_output", ""),
        ])

print(f"\n📁 Results saved to {output_json} and {output_csv}")