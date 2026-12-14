import json
import torch
import numpy as np
import pickle
import os
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from sentence_transformers import SentenceTransformer
from deepseek_vl.models import MultiModalityCausalLM
from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from tqdm import tqdm

# =====================================================
# CONFIGURATION
# =====================================================
MODEL_PATH = "deepseek-ai/deepseek-vl-1.3b-chat"
NUM_FRAMES = 4
RAG_TOP_K = 3
NUM_CHOICES = 4
MAX_SEQ_LEN = 512
BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 4
LEARNING_RATE = 1e-4            # reduced for 8‑bit stability
NUM_EPOCHS = 3
OUTPUT_DIR = "./deepseek_lora_finetuned"
DATASET_JSON = "deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json"
SUBSET_SIZE = 5000              # increase to 10000 or None for full dataset
CACHE_FILE = "train_samples_cache.pkl"

# =====================================================
# 1. LOAD MODEL WITH 8‑BIT + AUTO OFFLOAD
# =====================================================
print("Loading tokenizer and model (8‑bit, auto offload)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_enable_fp32_cpu_offload=True,
    bnb_8bit_compute_dtype=torch.float16,
)

try:
    model = MultiModalityCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        max_memory={0: "5GB", "cpu": "20GB"},
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
except Exception as e:
    print(f"❌ Model loading failed: {e}")
    print("\nIf you see this error, ensure you have set:")
    print("  export BNB_CUDA_VERSION=128")
    print("And consider upgrading PyTorch: pip install torch>=2.11.0")
    exit(1)

print("✅ Model loaded with automatic device placement.")

# Freeze the vision tower
for name, param in model.named_parameters():
    if "language_model" not in name:
        param.requires_grad = False

# Apply LoRA only to the language model
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model.language_model = get_peft_model(model.language_model, lora_config)

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {trainable_params} (≈ {trainable_params/1e6:.2f}M)")

torch.cuda.empty_cache()

# =====================================================
# 2. LOAD / PREPARE TRAINING DATASET (WITH CACHE)
# =====================================================
def load_or_prepare_dataset():
    if os.path.exists(CACHE_FILE) and SUBSET_SIZE is not None:
        print(f"Loading cached training samples from {CACHE_FILE}")
        with open(CACHE_FILE, "rb") as f:
            return pickle.load(f)

    print("Loading BDDX dataset...")
    bddx_reader = BDDXFramesReader(DATASET_JSON)
    all_items = []
    for vid, data in bddx_reader:
        all_items.append({"video_id": vid, "action": data["action"], "justification": data["justification"]})
    bddx_reader = BDDXFramesReader(DATASET_JSON)

    print("Building retrieval index...")
    retrieval_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    if torch.cuda.is_available():
        retrieval_model = retrieval_model.to("cuda")
    retrieval_corpus = [f"Action: {item['action']} Justification: {item['justification']}" for item in all_items]
    corpus_embeddings = retrieval_model.encode(
        retrieval_corpus,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    def retrieve_similar_examples(action, current_idx, k=RAG_TOP_K):
        query = retrieval_model.encode(action, convert_to_numpy=True, normalize_embeddings=True)
        sim = corpus_embeddings @ query
        sim[current_idx] = -1
        top_indices = sim.argsort()[-k:][::-1]
        return [{"action": all_items[i]["action"],
                 "justification": all_items[i]["justification"],
                 "score": float(sim[i])} for i in top_indices]

    def sample_frames(frames, n):
        if len(frames) <= n:
            return frames
        indices = np.linspace(0, len(frames)-1, n, dtype=int)
        return [frames[i] for i in indices]

    print("Preparing training samples...")
    train_samples = []
    for idx, (video_id, video_data) in enumerate(bddx_reader):
        if SUBSET_SIZE and idx >= SUBSET_SIZE:
            break

        current_idx = next((i for i, item in enumerate(all_items) if item["video_id"] == video_id), idx)
        frames = sample_frames(video_data["frames"], NUM_FRAMES)
        action = video_data["action"]
        correct_just = video_data["justification"]

        all_justs = [item["justification"] for item in all_items]
        wrong = np.random.choice([j for j in all_justs if j != correct_just], size=NUM_CHOICES-1, replace=False).tolist()
        options = [correct_just] + wrong
        np.random.shuffle(options)
        correct_letter = chr(65 + options.index(correct_just))

        retrieved = retrieve_similar_examples(action, current_idx, RAG_TOP_K)
        example_text = "\n".join([f"\nExample {i+1}\nAction:\n{ex['action']}\nJustification:\n{ex['justification']}"
                                  for i, ex in enumerate(retrieved)])
        placeholders = " ".join(["<image_placeholder>"] * len(frames))

        prompt = f"""
You are an autonomous driving reasoning expert.


Driving Frames:
{placeholders}


Current Driver Action:
{action}


Choose the most likely justification.

Options:
A. {options[0]}
B. {options[1]}
C. {options[2]}
D. {options[3]}

Answer ONLY A, B, C, or D.
"""
        train_samples.append({"prompt": prompt, "target": f" {correct_letter}"})

    print(f"Prepared {len(train_samples)} samples.")
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(train_samples, f)
    print(f"Cached training samples to {CACHE_FILE}")
    return train_samples

train_samples = load_or_prepare_dataset()

# =====================================================
# 3. DATA COLLATOR & DATALOADER (FIXED)
# =====================================================
def collate_fn(batch):
    prompts = [item["prompt"] for item in batch]
    targets = [item["target"] for item in batch]   # e.g., " C"
    full_texts = [p + t for p, t in zip(prompts, targets)]
    tokenized = tokenizer(
        full_texts,
        truncation=True,
        max_length=MAX_SEQ_LEN,
        padding="max_length",
        return_tensors="pt"
    )
    # Create labels: all -100 initially (ignored)
    labels = torch.full_like(tokenized["input_ids"], -100)

    # For each sample, set labels for the answer tokens only
    for i, (input_ids, target) in enumerate(zip(tokenized["input_ids"], targets)):
        # Find the end of non‑padding tokens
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

dataloader = DataLoader(
    train_samples,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

# =====================================================
# 4. OPTIMIZER & TRAINING LOOP
# =====================================================
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
model.train()
global_step = 0

for epoch in range(NUM_EPOCHS):
    print(f"\n=== Epoch {epoch+1}/{NUM_EPOCHS} ===")
    progress_bar = tqdm(dataloader, desc="Training")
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
        loss = loss / GRAD_ACCUM_STEPS
        loss.backward()

        if (step + 1) % GRAD_ACCUM_STEPS == 0:
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1

        progress_bar.set_postfix({"loss": loss.item() * GRAD_ACCUM_STEPS})

    epoch_dir = f"{OUTPUT_DIR}/epoch_{epoch+1}"
    os.makedirs(epoch_dir, exist_ok=True)
    model.language_model.save_pretrained(epoch_dir)
    tokenizer.save_pretrained(epoch_dir)
    print(f"Saved checkpoint to {epoch_dir}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
model.language_model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\n✅ Training complete! LoRA adapters saved to {OUTPUT_DIR}")