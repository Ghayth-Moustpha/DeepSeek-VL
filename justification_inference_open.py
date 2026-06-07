import json
import csv
import os
import subprocess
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
NUM_FRAMES =8
MAX_NEW_TOKENS = 256
DETERMINISTIC = True
OUTPUT_JSON = "openend_results_with_frame_info.json"
OUTPUT_CSV = "openend_results_with_frame_info.csv"
GLOBAL_SEED = 42

# ================================================
# Load dataset
# ================================================
bddx_reader = BDDXFramesReader("deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")

def sample_frames_with_indices(frame_list, n):
    """Return list of (frame_path, index) where index is position in original list."""
    if len(frame_list) <= n:
        return [(path, i) for i, path in enumerate(frame_list)]
    indices = np.linspace(0, len(frame_list)-1, n, dtype=int)
    return [(frame_list[i], i) for i in indices]

# ================================================
# Load model
# ================================================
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
# Evaluation loop with frame‑aware prompt
# ================================================
results = []

for idx, (video_id, video_data) in enumerate(tqdm(bddx_reader, total=NUM_VIDEOS)):
    if idx >= NUM_VIDEOS:
        break

    # Get frames with indices
    frame_info = sample_frames_with_indices(video_data["frames"], NUM_FRAMES)
    frames = [fpath for fpath, _ in frame_info]          # paths only for the wrapper
    frame_indices = [i for _, i in frame_info]

    action = video_data["action"]
    ground_truth_just = video_data["justification"]

    # Build a prompt that explicitly mentions the frame order
    # Example: "Frame 0: <image_placeholder>\nFrame 1: <image_placeholder>\n..."
    frame_lines = []
    for f_idx in frame_indices:
        frame_lines.append(f"Frame {f_idx}: <image_placeholder>")
    frames_text = "\n".join(frame_lines)

    user_prompt = f"{frames_text}\n\nWhy {action}?"

    # Optional system prompt (keep concise)
    system_prompt = (
        "You are an autonomous driving reasoning assistant. "
        "The frames are shown in chronological order. "
    )

    conversation = [
        {"role": "System", "content": system_prompt},
        {"role": "User", "content": user_prompt, "images": frames},
        {"role": "Assistant", "content": "Why {action}"}
    ]

    try:
        generation_params = dict(
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=0.0,
            use_cache=False,
        )
        payload = vl_wrapper.generate(conversation=conversation, **generation_params)
        generated = payload.get("text", "").strip()

        results.append({
            "video_id": video_id,
            "ground_truth_action": action,
            "ground_truth_justification": ground_truth_just,
            "generated_justification": generated,
            "prompt_used": user_prompt,
"frame_indices": [int(i) for i in frame_indices],
            "num_frames": NUM_FRAMES,
        })
        tqdm.write(f"✅ [{idx+1}/{NUM_VIDEOS}] {video_id[:12]} | {generated[:80]}...")

    except Exception as e:
        tqdm.write(f"❌ Error on {video_id}: {e}")
        results.append({"video_id": video_id, "error": str(e)})

# ================================================
# Save results
# ================================================
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "action", "ground_truth", "generated", "frame_indices"])
    for r in results:
        if "error" not in r:
            writer.writerow([r["video_id"], r["ground_truth_action"],
                             r["ground_truth_justification"], r["generated_justification"],
                             str(r["frame_indices"])])

print(f"\n✅ Done. Results saved to {OUTPUT_JSON} and {OUTPUT_CSV}")