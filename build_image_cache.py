
import os
import torch
import pickle
from PIL import Image
from tqdm import tqdm

from deepseek_vl.models import VLChatProcessor
from transformers import AutoModelForCausalLM, BitsAndBytesConfig


MODEL_PATH = "deepseek-ai/deepseek-vl-1.3b-chat"
DATA_DIR = "dataset/bdd_x_mcq"
CACHE_FILE = "image_cache.pkl"

DEVICE = "cuda"


# load processor + model (vision included but frozen usage)
processor = VLChatProcessor.from_pretrained(MODEL_PATH)

bnb = BitsAndBytesConfig(load_in_8bit=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    quantization_config=bnb,
    device_map="auto",
)

model.eval()
model.requires_grad_(False)


# -----------------------------
# SIMPLE DATASET LOADER
# -----------------------------
from bddx_mcq import BDDXMCQDataset
dataset = BDDXMCQDataset(DATA_DIR)


cache = {}

print("Building image embeddings cache...")

with torch.no_grad():
    for i in tqdm(range(len(dataset))):

        sample = dataset[i]

        frame_paths = sample["frame_paths"]

        images = [
            Image.open(frame_paths[0]).convert("RGB").resize((224,224)),
            Image.open(frame_paths[1]).convert("RGB").resize((224,224)),
        ]

        inputs = processor(
            conversations=[{"role":"User","content":"<image_placeholder> <image_placeholder>"}],
            images=images,
            force_batchify=True,
        )

        inputs = inputs.to(DEVICE)

        # 🔥 KEY STEP: extract image embeddings ONCE
        with torch.no_grad():
            vision_embeds = model.vision_tower(inputs.pixel_values)
            vision_embeds = model.projector(vision_embeds)

        cache[i] = vision_embeds.cpu()

# save cache
with open(CACHE_FILE, "wb") as f:
    pickle.dump(cache, f)

print("CACHE SAVED ✔")
