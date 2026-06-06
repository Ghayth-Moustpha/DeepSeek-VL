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
# Configuration (adjust as needed)
# ================================================
MODEL_PATH = "deepseek-ai/deepseek-vl-1.3b-chat"
NUM_VIDEOS = 50                 # how many videos to evaluate
NUM_FRAMES = 4                # number of frames to use (you used 2 before)
MAX_NEW_TOKENS = 256            # allow richer justifications while deterministic
DETERMINISTIC = True            # use greedy decoding (temperature=0)
OUTPUT_JSON = "openend_results.json"
OUTPUT_CSV = "openend_results.csv"

# Reproducibility
GLOBAL_SEED = 42

# ================================================
# Load dataset
# ================================================
bddx_reader = BDDXFramesReader("deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")

# We'll sample uniformly spaced frames (like in your original eval)
def sample_frames(frame_list, n):
    if len(frame_list) <= n:
        return frame_list
    indices = np.linspace(0, len(frame_list)-1, n, dtype=int)
    return [frame_list[i] for i in indices]

# ================================================
# Load model with low VRAM configuration
# ================================================
vl_wrapper = DeepSeekVLWrapper(
    model_path=MODEL_PATH,
    device_map="auto",
    offload_folder="./offload",
    offload_state_dict=True,
    max_memory={0: "5.6GB", "cpu": "16GB"},
    image_scale=1,              # as in your evaluation
    memory_profile="low_vram",    # essential for 1.3B on limited GPU
)

# ================================================
# Open‑end evaluation loop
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


def get_git_commit_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return None


set_global_seeds(GLOBAL_SEED)

results = []
for idx, (video_id, video_data) in enumerate(tqdm(bddx_reader, total=NUM_VIDEOS)):
    if idx >= NUM_VIDEOS:
        break

    frames = sample_frames(video_data["frames"], NUM_FRAMES)
    action = video_data["action"]
    ground_truth_just = video_data["justification"]

    # Improved deterministic prompt: explicit system role + optional few-shot
    system_prompt = (
        "You are a concise, evidence-focused assistant. Given the provided frames and the stated action, "
        "answer WHY the action occurred. Start with one short sentence as the direct justification, "
    )


    placeholders = " ".join(["<image_placeholder>"] * len(frames))
    user_prompt = f"{placeholders}\n why {action}\n"

    conversation = [
        {"role": "System", "content": system_prompt},
        {"role": "User", "content": user_prompt, "images": frames},
        {"role": "Assistant", "content": ""}
    ]

    try:
        # Deterministic generation settings to keep repeatability
        generation_params = dict(
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=0.0,
            use_cache=False,   # reduces VRAM pressure during generation
        )

        payload = vl_wrapper.generate(
            conversation=conversation,
            **generation_params,
        )
        generated_justification = payload.get("text", "").strip()

        # Log the result
        results.append({
            "video_id": video_id,
            "ground_truth_action": action,
            "ground_truth_justification": ground_truth_just,
            "generated_justification": generated_justification,
            "prompt_used": user_prompt,
            "system_prompt": system_prompt,
            "num_frames": NUM_FRAMES,
            "frame_indices": [video_data["frames"].index(f) for f in frames],
            "generation_params": generation_params,
            "seed": GLOBAL_SEED,
            "git_commit": get_git_commit_hash(),
        })

        tqdm.write(f"✅ [{idx+1:3d}/{NUM_VIDEOS}] {video_id[:12]:12} | "
                   f"Generated: {generated_justification[:50]}...")

    except Exception as e:
        tqdm.write(f"❌ Error on {video_id}: {e}")
        results.append({
            "video_id": video_id,
            "error": str(e)
        })
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# ================================================
# Save results
# ================================================
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "ground_truth_action", "ground_truth_justification",
                     "generated_justification", "prompt_used"])
    for r in results:
        if "error" not in r:
            writer.writerow([r["video_id"], r["ground_truth_action"],
                             r["ground_truth_justification"], r["generated_justification"],
                             r["prompt_used"]])

print("\n🎯 Open‑end baseline evaluation complete!")
print(f"📁 Results saved to {OUTPUT_JSON} and {OUTPUT_CSV}")