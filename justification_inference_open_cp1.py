import json
import csv
import torch
import random
import numpy as np
from tqdm import tqdm
from pathlib import Path

from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper

# ================================================
# Configuration
# ================================================
MODEL_PATH = "deepseek-ai/deepseek-vl-1.3b-chat"
NUM_VIDEOS = 50
NUM_FRAMES =8                   # best results with 2 frames
MAX_NEW_TOKENS_CAPTION = 128
MAX_NEW_TOKENS_JUSTIFICATION = 128
DETERMINISTIC = True
OUTPUT_JSON = "two_stage_results.json"
OUTPUT_CSV = "two_stage_results.csv"

# ================================================
# Load dataset
# ================================================
bddx_reader = BDDXFramesReader("deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")

def sample_uniform_frames(frame_list, n):
    if len(frame_list) <= n:
        return frame_list
    idx = np.linspace(0, len(frame_list)-1, n, dtype=int)
    return [frame_list[i] for i in idx]

# ================================================
# Load model
# ================================================
vl_wrapper = DeepSeekVLWrapper(
    model_path=MODEL_PATH,
    device_map="auto",
    offload_folder="./offload",
    offload_state_dict=True,
    max_memory={0: "5.6GB", "cpu": "16GB"},
    image_scale=0.5,
    memory_profile="low_vram",
)

# ================================================
# Two‑stage evaluation loop
# ================================================
results = []

for idx, (video_id, video_data) in enumerate(tqdm(bddx_reader, total=NUM_VIDEOS)):
    if idx >= NUM_VIDEOS:
        break

    frames = sample_uniform_frames(video_data["frames"], NUM_FRAMES)
    action = video_data["action"]
    gt_justification = video_data["justification"]

    # --------------------------------------------------
    # Stage 1: Generate caption
    # --------------------------------------------------
    placeholders = " ".join(["<image_placeholder>"] * len(frames))
    caption_prompt = f"{placeholders}\nDescribe the driving scene in one short sentence."

    caption_conversation = [
        {"role": "User", "content": caption_prompt, "images": frames},
        {"role": "Assistant", "content": ""}
    ]

    try:
        with torch.no_grad():
            caption_payload = vl_wrapper.generate(
                conversation=caption_conversation,
                max_new_tokens=MAX_NEW_TOKENS_CAPTION,
                do_sample=False,
                temperature=0.0,
                use_cache=True,
            )
        caption = caption_payload["text"].strip()
    except Exception as e:
        tqdm.write(f"❌ Caption error {video_id}: {e}")
        caption = ""

    # --------------------------------------------------
    # Stage 2: Generate justification from caption + action
    # --------------------------------------------------
    if caption:
        justification_prompt = (
            f"Scene description: {caption}\n\n"
            f"Given the scene above, why did the car perform this action?\n"
            f"Action: {action}\n"
            f"Answer:"
        )
    else:
        # fallback to simple prompt if caption failed
        justification_prompt = f"Why {action}? Answer:"

    # No images in this conversation – text only
    justification_conversation = [
        {"role": "User", "content": justification_prompt},
        {"role": "Assistant", "content": ""}
    ]

    try:
        with torch.no_grad():
            justification_payload = vl_wrapper.generate(
                conversation=justification_conversation,
                max_new_tokens=MAX_NEW_TOKENS_JUSTIFICATION,
                do_sample=False,
                temperature=0.0,
                use_cache=True,
            )
        final_justification = justification_payload["text"].strip()
    except Exception as e:
        tqdm.write(f"❌ Justification error {video_id}: {e}")
        final_justification = ""

    results.append({
        "video_id": video_id,
        "action": action,
        "ground_truth_justification": gt_justification,
        "generated_caption": caption,
        "generated_justification": final_justification,
        "num_frames": NUM_FRAMES,
        "frame_indices": [video_data["frames"].index(f) for f in frames],
    })

    tqdm.write(f"✅ [{idx+1:3d}/{NUM_VIDEOS}] {video_id[:12]:12} | "
               f"Caption: {caption[:60]}... | Just: {final_justification[:60]}...")

# ================================================
# Save results
# ================================================
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "action", "ground_truth_justification",
                     "generated_caption", "generated_justification"])
    for r in results:
        writer.writerow([r["video_id"], r["action"],
                         r["ground_truth_justification"],
                         r["generated_caption"],
                         r["generated_justification"]])

print("\n🎯 Two‑stage evaluation complete!")
print(f"📁 Results saved to {OUTPUT_JSON} and {OUTPUT_CSV}")