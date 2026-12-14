import os
import shutil
import random
import json
from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from PIL import Image
import numpy as np

# =============================
# CONFIG
# =============================
DATASET_JSON = "deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json"
SPLIT_FILE = "dataset_split_80.json"

OUTPUT_DIR = "human_eval_export"
FRAMES_DIR = os.path.join(OUTPUT_DIR, "frames")

NUM_SAMPLES = 50
FRAME_STRIDE = 4
SEED = 42

random.seed(SEED)

os.makedirs(FRAMES_DIR, exist_ok=True)

# =============================
# LOAD SPLIT
# =============================
with open(SPLIT_FILE, "r") as f:
    split = json.load(f)

test_ids = set(split["test"])

# =============================
# LOAD DATASET
# =============================
reader = BDDXFramesReader(DATASET_JSON)

all_data = []
for vid, data in reader:
    if vid in test_ids:
        all_data.append((vid, data))

print(f"Total test videos: {len(all_data)}")

# =============================
# SAMPLE 50 VIDEOS
# =============================
samples = random.sample(all_data, NUM_SAMPLES)

# =============================
# FRAME SAVER (FIXED)
# =============================
def save_frame(frame, path):
    """
    Handles:
    - string path (MOST LIKELY CASE)
    - PIL image
    - numpy array
    """

    # CASE 1: frame is already a file path → COPY IT
    if isinstance(frame, str):
        shutil.copy2(frame, path)
        return

    # CASE 2: PIL image
    if isinstance(frame, Image.Image):
        frame.save(path)
        return

    # CASE 3: numpy array
    if isinstance(frame, np.ndarray):
        Image.fromarray(frame).save(path)
        return

    raise TypeError(f"Unsupported frame type: {type(frame)}")

# =============================
# EXPORT
# =============================
export_index = []

for vid, data in samples:

    vid_dir = os.path.join(FRAMES_DIR, vid)
    os.makedirs(vid_dir, exist_ok=True)

    frames = data["frames"][::FRAME_STRIDE]

    frame_paths = []

    for i, frame in enumerate(frames):
        frame_path = os.path.join(vid_dir, f"{i:04d}.jpg")
        save_frame(frame, frame_path)
        frame_paths.append(frame_path)

    export_index.append({
        "video_id": vid,
        "action": data["action"],
        "justification": data["justification"],
        "frames": frame_paths
    })

# =============================
# SAVE INDEX JSON
# =============================
os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(os.path.join(OUTPUT_DIR, "index.json"), "w") as f:
    json.dump(export_index, f, indent=2)

print("DONE.")
print(f"Samples exported: {len(export_index)}")
print(f"Frames folder: {FRAMES_DIR}")
print(f"Index file: {OUTPUT_DIR}/index.json")