# fine_tune_deepseek_bddx.py
# Script for fine‑tuning DeepSeek‑VL 1.3B on BDD‑X multiple‑choice justification task.
# Uses LoRA, 8‑bit quantisation, retrieval‑augmented prompts, and gradient checkpointing.
# Designed for publication – training only, no test evaluation.

import json
import torch
import numpy as np
import pickle
import os
import time
from collections import defaultdict
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from sentence_transformers import SentenceTransformer
from deepseek_vl.models import MultiModalityCausalLM
from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from types import SimpleNamespace

# =============================================================================
# CONFIGURATION
# =============================================================================
cfg = SimpleNamespace(
    model_path="deepseek-ai/deepseek-vl-1.3b-chat",
    num_frames=4,
    rag_top_k=3,
    max_seq_len=512,
    batch_size=1,
    grad_accum_steps=4,
    learning_rate=1e-4,
    num_epochs=3,
    output_dir="./deepseek_lora_finetuned",
    dataset_json="deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json",
    train_ratio=0.8,
    seed=42,
    cache_file="train_samples_cache.pkl",
    split_file="dataset_split.json",
)

np.random.seed(cfg.seed)
torch.manual_seed(cfg.seed)

# =============================================================================
# 1. LOAD DATASET AND CREATE TRAIN/VALID SPLIT
# =============================================================================
print("Loading BDD-X dataset...")
bddx_reader = BDDXFramesReader(cfg.dataset_json)
all_videos = []
for vid, data in bddx_reader:
    all_videos.append({
        "video_id": vid,
        "action": data["action"],
        "justification": data["justification"],
        "frames": data["frames"]
    })
print(f"Total videos: {len(all_videos)}")

video_ids = [v["video_id"] for v in all_videos]
train_ids, val_ids = train_test_split(
    video_ids, train_size=cfg.train_ratio, random_state=cfg.seed
)
print(f"Train videos: {len(train_ids)}, Validation videos: {len(val_ids)}")

# Save split for reproducibility
with open(cfg.split_file, "w") as f:
    json.dump({"train": train_ids, "val": val_ids}, f, indent=2)
print(f"Split saved to {cfg.split_file}")

video_data_map = {v["video_id"]: v for v in all_videos}
train_videos = [video_data_map[vid] for vid in train_ids]
val_videos   = [video_data_map[vid] for vid in val_ids]

# =============================================================================
# 2. BUILD RETRIEVAL INDEX (TRAIN ONLY)
# =============================================================================
print("Building retrieval index on TRAIN set only...")
retrieval_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
if torch.cuda.is_available():
    retrieval_model = retrieval_model.to("cuda")

train_retrieval_corpus = [
    f"Action: {v['action']} Justification: {v['justification']}"
    for v in train_videos
]
corpus_embeddings = retrieval_model.encode(
    train_retrieval_corpus,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

train_id_to_idx = {v["video_id"]: i for i, v in enumerate(train_videos)}

def retrieve_similar_examples(action, current_video_id, k=cfg.rag_top_k):
    """Retrieve top‑k similar justifications from training set,
       excluding current video if it belongs to training."""
    query = retrieval_model.encode(
        action, convert_to_numpy=True, normalize_embeddings=True
    )
    sim = corpus_embeddings @ query
    if current_video_id in train_id_to_idx:
        sim[train_id_to_idx[current_video_id]] = -1  # mask self
    top_indices = sim.argsort()[-k:][::-1]
    return [
        {
            "action": train_videos[i]["action"],
            "justification": train_videos[i]["justification"],
            "score": float(sim[i])
        }
        for i in top_indices
    ]

def sample_frames(frames, n):
    if len(frames) <= n:
        return frames
    indices = np.linspace(0, len(frames)-1, n, dtype=int)
    return [frames[i] for i in indices]

# =============================================================================
# 3. PREPARE TRAINING SAMPLES (WITH CACHING)
# =============================================================================
def prepare_samples(videos, is_train=True):
    """Convert each video into a prompt‑target pair for fine‑tuning."""
    samples = []
    all_justs = [v["justification"] for v in all_videos]
    for video in tqdm(videos, desc=f"Preparing {'train' if is_train else 'val'} samples"):
        frames = sample_frames(video["frames"], cfg.num_frames)
        action = video["action"]
        correct_just = video["justification"]

        # Build distractors from the full dataset (but retrieval only from train)
        wrong = np.random.choice(
            [j for j in all_justs if j != correct_just],
            size=cfg.num_choices - 1, replace=False
        ).tolist() if cfg.num_choices > 1 else []
        options = [correct_just] + wrong
        np.random.shuffle(options)
        correct_letter = chr(65 + options.index(correct_just))

        retrieved = retrieve_similar_examples(action, video["video_id"], cfg.rag_top_k)
        example_text = "\n".join([
            f"\nExample {i+1}\nAction:\n{ex['action']}\nJustification:\n{ex['justification']}"
            for i, ex in enumerate(retrieved)
        ])
        placeholders = " ".join(["<image_placeholder>"] * len(frames))

        prompt = f"""
You are an autonomous driving reasoning expert.

Below are similar examples from the dataset (training examples only):

{example_text}

Current Driver Action:
{action}

Driving Frames:
{placeholders}

Choose the most likely justification.

Options:
A. {options[0]}
B. {options[1]}
C. {options[2]}
D. {options[3]}

Answer ONLY A, B, C, or D.
"""
        samples.append({
            "prompt": prompt,
            "target": f" {correct_letter}"   # leading space for tokenisation
        })
    return samples

# Load or create cached training samples
if os.path.exists(cfg.cache_file):
    print(f"Loading cached training samples from {cfg.cache_file}")
    with open(cfg.cache_file, "rb") as f:
        train_samples = pickle.load(f)
else:
    train_samples = prepare_samples(train_videos, is_train=True)
    with open(cfg.cache_file, "wb") as f:
        pickle.dump(train_samples, f)
    print(f"Cached training samples to {cfg.cache_file}")

print(f"Prepared {len(train_samples)} training samples.")

# =============================================================================
# 4. LOAD MODEL (8‑BIT) + LORA + GRADIENT CHECKPOINTING
# =============================================================================
print("Loading tokenizer and model (8‑bit)...")
tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_enable_fp32_cpu_offload=True,
    bnb_8bit_compute_dtype=torch.float16,
)

model = MultiModalityCausalLM.from_pretrained(
    cfg.model_path,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory={0: "5GB", "cpu": "20GB"},
    trust_remote_code=True,
    torch_dtype=torch.float16,
)
print("✅ Base model loaded.")

# Freeze vision tower (only language model trainable)
for name, param in model.named_parameters():
    if "language_model" not in name:
        param.requires_grad = False

# LoRA configuration
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model.language_model = get_peft_model(model.language_model, lora_config)

# Enable gradient checkpointing to reduce memory
model.language_model.gradient_checkpointing_enable()
print("Gradient checkpointing enabled.")

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {trainable_params} (≈ {trainable_params/1e6:.2f}M)")

torch.cuda.empty_cache()

# =============================================================================
# 5. DATA COLLATOR (MASKED LABELS – ONLY ANSWER TOKEN TRAINED)
# =============================================================================
def collate_fn(batch):
    prompts = [item["prompt"] for item in batch]
    targets = [item["target"] for item in batch]      # e.g., " C"
    full_texts = [p + t for p, t in zip(prompts, targets)]

    tokenized = tokenizer(
        full_texts,
        truncation=True,
        max_length=cfg.max_seq_len,
        padding="max_length",
        return_tensors="pt"
    )

    labels = torch.full_like(tokenized["input_ids"], -100)
    for i, (input_ids, target) in enumerate(zip(tokenized["input_ids"], targets)):
        non_pad = (input_ids != tokenizer.pad_token_id).nonzero(as_tuple=True)[0]
        if len(non_pad) == 0:
            continue
        last_non_pad = non_pad[-1].item()
        target_tokens = tokenizer(target, add_special_tokens=False)["input_ids"]
        start = last_non_pad - len(target_tokens) + 1
        if start >= 0:
            labels[i, start:start+len(target_tokens)] = input_ids[start:start+len(target_tokens)]

    tokenized["labels"] = labels
    return tokenized

train_loader = DataLoader(
    train_samples,
    batch_size=cfg.batch_size,
    shuffle=True,
    collate_fn=collate_fn
)

# =============================================================================
# 6. TRAINING LOOP
# =============================================================================
optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
model.train()
global_step = 0

for epoch in range(cfg.num_epochs):
    print(f"\n=== Epoch {epoch+1}/{cfg.num_epochs} ===")
    progress_bar = tqdm(train_loader, desc="Training")
    for step, batch in enumerate(progress_bar):
        input_ids = batch["input_ids"].to(model.device)
        attention_mask = batch["attention_mask"].to(model.device)
        labels = batch["labels"].to(model.device)

        outputs = model.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs.loss
        loss = loss / cfg.grad_accum_steps
        loss.backward()

        if (step + 1) % cfg.grad_accum_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1

        progress_bar.set_postfix({"loss": loss.item() * cfg.grad_accum_steps})

    # Save checkpoint after each epoch
    epoch_dir = f"{cfg.output_dir}/epoch_{epoch+1}"
    os.makedirs(epoch_dir, exist_ok=True)
    model.language_model.save_pretrained(epoch_dir)
    tokenizer.save_pretrained(epoch_dir)
    print(f"Saved checkpoint to {epoch_dir}")

# Save final LoRA adapter
os.makedirs(cfg.output_dir, exist_ok=True)
model.language_model.save_pretrained(cfg.output_dir)
tokenizer.save_pretrained(cfg.output_dir)
print(f"\n✅ Fine‑tuning complete! LoRA adapters saved to {cfg.output_dir}")