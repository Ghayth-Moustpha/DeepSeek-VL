import json
import csv
import os
import torch
import random
import numpy as np
from tqdm import tqdm
from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper

# ================================================
# Configuration
# ================================================
MODEL_PATH = "deepseek-ai/deepseek-vl-1.3b-chat"
NUM_VIDEOS = 5
NUM_FRAMES = 4
NUM_CANDIDATES = 10          # Sample more frames for validation
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.3            # Lower for more deterministic action prediction
OUTPUT_JSON = "validated_openend_results.json"
OUTPUT_CSV = "validated_openend_results.csv"
GLOBAL_SEED = 42

# ================================================
# Load dataset
# ================================================
bddx_reader = BDDXFramesReader("deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")

def sample_frames_with_indices(frame_list, n):
    """Return list of (frame_path, original_index)"""
    if len(frame_list) <= n:
        return [(path, i) for i, path in enumerate(frame_list)]
    indices = np.linspace(0, len(frame_list)-1, n, dtype=int)
    return [(frame_list[i], i) for i in indices]


def fuzzy_action_match(predicted: str, ground_truth: str) -> bool:
    """Fuzzy matching between predicted and ground truth action"""
    gt = ground_truth.lower().strip()
    pred = predicted.lower().strip()
    
    # Direct or substring match
    if gt in pred or pred in gt:
        return True
    
    # Keyword overlap
    gt_words = set(gt.split())
    pred_words = set(pred.split())
    overlap = len(gt_words & pred_words)
    return overlap >= 1  # at least one key word matches


# ================================================
# Load model
# ================================================
print("Loading DeepSeek-VL-1.3B...")
vl_wrapper = DeepSeekVLWrapper(
    model_path=MODEL_PATH,
    device_map="auto",
    offload_folder="./offload",
    offload_state_dict=True,
    max_memory={0: "5.6GB", "cpu": "16GB"},
    image_scale=1,
    memory_profile="low_vram",
)

# ================================================
# Seeding
# ================================================
def set_global_seeds(seed: int):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_global_seeds(GLOBAL_SEED)

# ================================================
# Main Evaluation Loop
# ================================================
results = []

for idx, (video_id, video_data) in enumerate(tqdm(bddx_reader, total=NUM_VIDEOS)):
    if idx >= NUM_VIDEOS:
        break

    action = video_data["action"]
    ground_truth_just = video_data["justification"]
    all_frames = video_data["frames"]

    # Step 1: Sample more candidate frames
    candidate_info = sample_frames_with_indices(all_frames, NUM_CANDIDATES)
    candidate_paths = [fpath for fpath, _ in candidate_info]
    candidate_indices = [i for _, i in candidate_info]

    validated_frames = []
    validated_indices = []
    action_predictions = []

    print(f"\nVideo ID: {video_id} | Ground Truth Action: {action}")

    # Step 2: Predict action for each candidate frame individually
    for fpath, orig_idx in zip(candidate_paths, candidate_indices):
        # Action prediction prompt
        conv_action = [
            {
                "role": "User", 
                "content": f"<image>\nWhat is the main driving action the ego vehicle is performing in this frame? "
                          f"Answer in 3-6 words only (e.g. turning left, braking, accelerating, changing lane, stopping).",
                "images": [fpath]
            },
            {"role": "Assistant", "content": ""}
        ]

        try:
            payload = vl_wrapper.generate(
                conversation=conv_action,
                max_new_tokens=64,
                do_sample=False,          # deterministic for action prediction
                temperature=0.1,
            )
            pred_action = payload.get("text", "").strip()
            action_predictions.append(pred_action)

            if fuzzy_action_match(pred_action, action):
                validated_frames.append(fpath)
                validated_indices.append(orig_idx)
                print(f"  ✓ Frame {orig_idx:3d} → {pred_action} [MATCH]")
            else:
                print(f"  ✗ Frame {orig_idx:3d} → {pred_action}")

        except Exception as e:
            print(f"  Error on frame {orig_idx}: {e}")

    # Step 3: Select final frames (validated first)
    if len(validated_frames) >= NUM_FRAMES:
        final_frames = validated_frames[:NUM_FRAMES]
        final_indices = validated_indices[:NUM_FRAMES]
        validation_rate = 1.0
    elif len(validated_frames) > 0:
        final_frames = validated_frames + candidate_paths[:NUM_FRAMES - len(validated_frames)]
        final_indices = validated_indices + candidate_indices[:NUM_FRAMES - len(validated_indices)]
        validation_rate = len(validated_frames) / NUM_CANDIDATES
    else:
        # Full fallback
        final_frames = candidate_paths[:NUM_FRAMES]
        final_indices = candidate_indices[:NUM_FRAMES]
        validation_rate = 0.0

    # Step 4: Generate justification using validated (or fallback) frames
    image_placeholders = " ".join(["<image_placeholder>"] * len(final_frames))
    user_prompt = (
        f"{image_placeholders}\n"
        f"Why did the driver {action}?"
    )

    conversation = [
        {"role": "User", "content": user_prompt, "images": final_frames},
        {"role": "Assistant", "content": ""}
    ]

    try:
        payload = vl_wrapper.generate(
            conversation=conversation,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            use_cache=False,
        )
        generated_just = payload.get("text", "").strip()

        print(f"Validation rate: {validation_rate:.1%} | Final frames: {len(final_frames)}")
        print(f"Generated Justification: {generated_just[:200]}...\n")

        results.append({
            "video_id": video_id,
            "ground_truth_action": action,
            "ground_truth_justification": ground_truth_just,
            "generated_justification": generated_just,
            "validated_frame_count": len(validated_frames),
            "validation_rate": validation_rate,
            "final_frame_indices": [int(i) for i in final_indices],
            "num_final_frames": len(final_frames),
            "action_predictions": action_predictions[:NUM_CANDIDATES],
        })

    except Exception as e:
        print(f"Error generating justification: {e}")
        results.append({
            "video_id": video_id,
            "error": str(e),
            "validated_frame_count": len(validated_frames)
        })

# ================================================
# Save results
# ================================================
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "video_id", "action", "validation_rate", "validated_frames", 
        "final_frames", "ground_truth", "generated"
    ])
    for r in results:
        if "error" not in r:
            writer.writerow([
                r["video_id"],
                r["ground_truth_action"],
                f"{r['validation_rate']:.1%}",
                r["validated_frame_count"],
                r["num_final_frames"],
                r["ground_truth_justification"],
                r["generated_justification"]
            ])

print(f"\n✅ Done! Results saved to {OUTPUT_JSON} and {OUTPUT_CSV}")
print(f"Processed {len(results)} videos with frame validation.")