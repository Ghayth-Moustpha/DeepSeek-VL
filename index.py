import json
import torch
import numpy as np
import pickle
import os
import time
import re
import csv
from collections import defaultdict
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from sentence_transformers import SentenceTransformer
from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor
from deepseek_vl.utils.io import load_pil_images
from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from tqdm import tqdm
from sklearn.model_selection import train_test_split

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
LEARNING_RATE = 1e-4
NUM_EPOCHS = 3
OUTPUT_DIR = "./deepseek_lora_finetuned_80"
DATASET_JSON = "deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json"
TRAIN_RATIO = 0.8
SEED = 42
CACHE_FILE = "train_samples_cache_80.pkl"
SPLIT_FILE = "dataset_split_80.json"

np.random.seed(SEED)
torch.manual_seed(SEED)

# =====================================================
# 1. LOAD FULL DATASET AND SPLIT 80/20
# =====================================================
print("Loading BDDX dataset...")
bddx_reader = BDDXFramesReader(DATASET_JSON)
all_videos = []
for vid, data in bddx_reader:
    all_videos.append({
        "video_id": vid,
        "action": data["action"],
        "justification": data["justification"],
        "frames": data["frames"]   # store for later
    })
print(f"Total videos: {len(all_videos)}")

video_ids = [v["video_id"] for v in all_videos]
train_ids, test_ids = train_test_split(video_ids, train_size=TRAIN_RATIO, random_state=SEED)
print(f"Train videos: {len(train_ids)}, Test videos: {len(test_ids)}")

# Save split for reproducibility
with open(SPLIT_FILE, "w") as f:
    json.dump({"train": train_ids, "test": test_ids}, f, indent=2)
print(f"Split saved to {SPLIT_FILE}")

# Dictionaries for quick lookup
video_data_map = {v["video_id"]: v for v in all_videos}
train_videos = [video_data_map[vid] for vid in train_ids]
test_videos = [video_data_map[vid] for vid in test_ids]

# =====================================================
# 2. BUILD RETRIEVAL INDEX USING ONLY TRAIN SET
# =====================================================
print("Building retrieval index on TRAIN set only...")
retrieval_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
if torch.cuda.is_available():
    retrieval_model = retrieval_model.to("cuda")
train_retrieval_corpus = [f"Action: {v['action']} Justification: {v['justification']}" for v in train_videos]
corpus_embeddings = retrieval_model.encode(
    train_retrieval_corpus,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

# Map video_id to index in the retrieval corpus
train_id_to_idx = {v["video_id"]: i for i, v in enumerate(train_videos)}

def retrieve_similar_examples(action, current_video_id, k=RAG_TOP_K):
    """Retrieve from TRAIN set only, exclude current video if it belongs to train set."""
    query = retrieval_model.encode(action, convert_to_numpy=True, normalize_embeddings=True)
    sim = corpus_embeddings @ query
    if current_video_id in train_id_to_idx:
        sim[train_id_to_idx[current_video_id]] = -1
    top_indices = sim.argsort()[-k:][::-1]
    return [{"action": train_videos[i]["action"],
             "justification": train_videos[i]["justification"],
             "score": float(sim[i])} for i in top_indices]

def sample_frames(frames, n):
    if len(frames) <= n:
        return frames
    indices = np.linspace(0, len(frames)-1, n, dtype=int)
    return [frames[i] for i in indices]

# =====================================================
# 3. PREPARE TRAINING SAMPLES (CACHED)
# =====================================================
def prepare_samples(videos, is_train=True):
    samples = []
    for video in tqdm(videos, desc=f"Preparing {'train' if is_train else 'test'} samples"):
        frames = sample_frames(video["frames"], NUM_FRAMES)
        action = video["action"]
        correct_just = video["justification"]

        # Build distractors from full dataset (but retrieval is from train only)
        all_justs = [v["justification"] for v in all_videos]
        wrong = np.random.choice([j for j in all_justs if j != correct_just],
                                 size=NUM_CHOICES-1, replace=False).tolist()
        options = [correct_just] + wrong
        np.random.shuffle(options)
        correct_letter = chr(65 + options.index(correct_just))

        retrieved = retrieve_similar_examples(action, video["video_id"], RAG_TOP_K)
        example_text = "\n".join([f"\nExample {i+1}\nAction:\n{ex['action']}\nJustification:\n{ex['justification']}"
                                  for i, ex in enumerate(retrieved)])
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
        samples.append({"prompt": prompt, "target": f" {correct_letter}"})
    return samples

# Check cache for training samples
if os.path.exists(CACHE_FILE):
    print(f"Loading cached training samples from {CACHE_FILE}")
    with open(CACHE_FILE, "rb") as f:
        train_samples = pickle.load(f)
else:
    train_samples = prepare_samples(train_videos, is_train=True)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(train_samples, f)
    print(f"Cached training samples to {CACHE_FILE}")

print(f"Prepared {len(train_samples)} training samples.")

# =====================================================
# 4. LOAD MODEL (8‑BIT) AND APPLY LORA + GRADIENT CHECKPOINTING
# =====================================================
print("Loading tokenizer and model (8‑bit)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_enable_fp32_cpu_offload=True,
    bnb_8bit_compute_dtype=torch.float16,
)

model = MultiModalityCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory={0: "5GB", "cpu": "20GB"},
    trust_remote_code=True,
    torch_dtype=torch.float16,
)
print("✅ Base model loaded.")

# Freeze vision tower
for name, param in model.named_parameters():
    if "language_model" not in name:
        param.requires_grad = False

# LoRA config
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model.language_model = get_peft_model(model.language_model, lora_config)

# ENABLE GRADIENT CHECKPOINTING (saves memory, keeps 512/4)
model.language_model.gradient_checkpointing_enable()
print("Gradient checkpointing enabled.")

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {trainable_params} (≈ {trainable_params/1e6:.2f}M)")

torch.cuda.empty_cache()

# =====================================================
# 5. DATA COLLATOR (MASKED LABELS)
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

train_loader = DataLoader(train_samples, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

# =====================================================
# 6. TRAINING LOOP
# =====================================================
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
model.train()
global_step = 0

for epoch in range(NUM_EPOCHS):
    print(f"\n=== Epoch {epoch+1}/{NUM_EPOCHS} ===")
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
        loss = loss / GRAD_ACCUM_STEPS
        loss.backward()

        if (step + 1) % GRAD_ACCUM_STEPS == 0:
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1

        progress_bar.set_postfix({"loss": loss.item() * GRAD_ACCUM_STEPS})

    # Save checkpoint per epoch
    epoch_dir = f"{OUTPUT_DIR}/epoch_{epoch+1}"
    os.makedirs(epoch_dir, exist_ok=True)
    model.language_model.save_pretrained(epoch_dir)
    tokenizer.save_pretrained(epoch_dir)
    print(f"Saved checkpoint to {epoch_dir}")

# Save final adapter
os.makedirs(OUTPUT_DIR, exist_ok=True)
model.language_model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\n✅ Training complete! LoRA adapters saved to {OUTPUT_DIR}")

# =====================================================
# 7. EVALUATION ON HELD‑OUT TEST SET
# =====================================================
print("\n" + "="*60)
print("Preparing test samples for evaluation...")
test_samples = prepare_samples(test_videos, is_train=False)
print(f"Prepared {len(test_samples)} test samples.")

# Load processor for inference
processor = VLChatProcessor.from_pretrained(MODEL_PATH)

# Monkey‑patch for PEFT compatibility
def _prepare_inputs_for_generation(self, *args, **kwargs):
    return self.language_model.prepare_inputs_for_generation(*args, **kwargs)
model.prepare_inputs_for_generation = _prepare_inputs_for_generation.__get__(model)

def generate_response(prompt, images):
    conversation = [
        {"role": "User", "content": prompt, "images": images},
        {"role": "Assistant", "content": ""}
    ]
    pil_images = load_pil_images(conversation)
    inputs = processor(
        conversations=conversation,
        images=pil_images,
        force_batchify=True
    ).to(model.device)
    inputs.pixel_values = inputs.pixel_values.to(model.dtype)
    inputs_embeds = model.prepare_inputs_embeds(**inputs)
    with torch.no_grad():
        outputs = model.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=inputs.attention_mask,
            pad_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=128,
            do_sample=False,
            temperature=0.0,
            use_cache=True,
        )
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = answer.replace("Ġ", " ").replace("Ċ", "\n").strip()
    return answer

# Run evaluation
results = []
latencies = []
correct_count = 0
confusion = defaultdict(lambda: defaultdict(int))
start_eval = time.perf_counter()

print(f"Evaluating on {len(test_videos)} test samples...")
for idx, video in enumerate(tqdm(test_videos, desc="Evaluating")):
    frames = sample_frames(video["frames"], NUM_FRAMES)
    action = video["action"]
    correct_just = video["justification"]

    all_justs = [v["justification"] for v in all_videos]
    wrong = np.random.choice([j for j in all_justs if j != correct_just],
                             size=NUM_CHOICES-1, replace=False).tolist()
    options = [correct_just] + wrong
    np.random.shuffle(options)
    correct_letter = chr(65 + options.index(correct_just))

    retrieved = retrieve_similar_examples(action, video["video_id"], RAG_TOP_K)
    example_text = "\n".join([f"\nExample {i+1}\nAction:\n{ex['action']}\nJustification:\n{ex['justification']}"
                              for i, ex in enumerate(retrieved)])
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

    try:
        t0 = time.perf_counter()
        raw_answer = generate_response(prompt, frames)
        latency = time.perf_counter() - t0
        latencies.append(latency)

        match = re.search(r"([ABCD])", raw_answer.upper())
        pred = match.group(1) if match else "UNKNOWN"
        is_correct = (pred == correct_letter)
        if is_correct:
            correct_count += 1
        confusion[correct_letter][pred] += 1

        results.append({
            "video_id": video["video_id"],
            "gt": correct_letter,
            "pred": pred,
            "correct": is_correct,
            "latency": latency,
            "raw_output": raw_answer
        })
    except Exception as e:
        print(f"Error on {video['video_id']}: {e}")
        results.append({"video_id": video["video_id"], "error": str(e)})

# Compute final metrics
valid = [r for r in results if "correct" in r]
accuracy = correct_count / len(valid) if valid else 0
lat = np.array(latencies)
lat_mean = float(np.mean(lat)) if len(lat) else 0
lat_p95 = float(np.percentile(lat, 95)) if len(lat) else 0
lat_p99 = float(np.percentile(lat, 99)) if len(lat) else 0

labels = ["A", "B", "C", "D"]
precision, recall, f1 = {}, {}, {}
for l in labels:
    tp = confusion[l][l]
    fp = sum(confusion[x][l] for x in labels if x != l)
    fn = sum(confusion[l][x] for x in labels if x != l)
    precision[l] = tp / (tp+fp) if (tp+fp) else 0
    recall[l] = tp / (tp+fn) if (tp+fn) else 0
    f1[l] = 2 * precision[l] * recall[l] / (precision[l]+recall[l]) if (precision[l]+recall[l]) else 0
macro_f1 = sum(f1.values()) / len(f1)

total_eval_time = time.perf_counter() - start_eval
throughput = len(valid) / total_eval_time if total_eval_time else 0

print("\n" + "="*60)
print("FINAL TEST RESULTS (on held‑out 20% split)")
print("="*60)
print(f"Test set size : {len(valid)}")
print(f"Accuracy      : {accuracy*100:.2f}%")
print(f"Latency mean  : {lat_mean:.3f}s")
print(f"P95 latency   : {lat_p95:.3f}s")
print(f"P99 latency   : {lat_p99:.3f}s")
print(f"Macro F1      : {macro_f1:.3f}")
print(f"Throughput    : {throughput:.2f} samples/sec")
print("\nPer‑class metrics:")
for l in labels:
    print(f"  {l}: P={precision[l]:.2f} R={recall[l]:.2f} F1={f1[l]:.2f}")
print("="*60)

# Save metrics and predictions
metrics_summary = {
    "test_size": len(valid),
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "latency_mean": lat_mean,
    "latency_p95": lat_p95,
    "latency_p99": lat_p99,
    "throughput": throughput,
    "per_class": {l: {"precision": precision[l], "recall": recall[l], "f1": f1[l]} for l in labels}
}
with open("test_metrics_80.json", "w") as f:
    json.dump(metrics_summary, f, indent=2)
with open("test_predictions_80.json", "w") as f:
    json.dump(results, f, indent=2)
with open("test_predictions_80.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "gt", "pred", "correct", "latency"])
    for r in results:
        writer.writerow([r.get("video_id"), r.get("gt"), r.get("pred"), r.get("correct"), r.get("latency")])

print("\nSaved evaluation results:")
print("  - test_metrics_80.json")
print("  - test_predictions_80.json / .csv")