# evaluate_deepseek_bddx.py
# Script for evaluating a fine‑tuned DeepSeek‑VL model on the BDD‑X MCQ task.
# Uses the same configuration and split as the training script.
# Outputs accuracy, latency, per‑class F1, and detailed predictions.

import json
import torch
import numpy as np
import time
import re
import csv
from collections import defaultdict
from types import SimpleNamespace
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor
from deepseek_vl.utils.io import load_pil_images
from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from tqdm import tqdm

# =============================================================================
# CONFIGURATION
# =============================================================================
cfg = SimpleNamespace(
    model_path="deepseek-ai/deepseek-vl-1.3b-chat",
    lora_path="./deepseek_lora_finetuned",          # path to final LoRA adapter
    num_frames=4,
    rag_top_k=3,
    num_choices=4,
    dataset_json="deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json",
    split_file="dataset_split.json",                # saved during training
    output_json="test_results.json",
    output_csv="test_results.csv",
    output_metrics="test_metrics.json",
    seed=42,
    max_new_tokens=128,
)

np.random.seed(cfg.seed)
torch.manual_seed(cfg.seed)

# =============================================================================
# 1. LOAD DATASET AND TRAIN/TEST SPLIT
# =============================================================================
print("Loading dataset and split...")
with open(cfg.split_file, "r") as f:
    split = json.load(f)
train_ids = set(split["train"])
test_ids = set(split["test"])
print(f"Train videos: {len(train_ids)}, Test videos: {len(test_ids)}")

# Load full dataset once
bddx_reader = BDDXFramesReader(cfg.dataset_json)
all_items = []
for vid, data in bddx_reader:
    all_items.append({
        "video_id": vid,
        "action": data["action"],
        "justification": data["justification"],
        "frames": data["frames"]
    })

# Separate train and test items
train_items = [item for item in all_items if item["video_id"] in train_ids]
test_items = [item for item in all_items if item["video_id"] in test_ids]

print(f"Loaded {len(train_items)} training samples, {len(test_items)} test samples.")

# =============================================================================
# 2. BUILD RETRIEVAL INDEX (TRAIN ONLY)
# =============================================================================
print("Building retrieval index on TRAIN set only...")
retrieval_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
if torch.cuda.is_available():
    retrieval_model = retrieval_model.to("cuda")

retrieval_corpus = [
    f"Action: {item['action']} Justification: {item['justification']}"
    for item in train_items
]
corpus_embeddings = retrieval_model.encode(
    retrieval_corpus,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)
train_id_to_idx = {item["video_id"]: i for i, item in enumerate(train_items)}

def retrieve_similar_examples(action, current_video_id, k=cfg.rag_top_k):
    """Retrieve k most similar justifications from the training set.
    If current_video_id belongs to train set (should never happen during test),
    it is masked out to prevent self‑retrieval."""
    query = retrieval_model.encode(
        action, convert_to_numpy=True, normalize_embeddings=True
    )
    sim = corpus_embeddings @ query
    if current_video_id in train_id_to_idx:
        sim[train_id_to_idx[current_video_id]] = -1.0   # mask self
    top_indices = sim.argsort()[-k:][::-1]
    return [
        {
            "action": train_items[i]["action"],
            "justification": train_items[i]["justification"],
            "score": float(sim[i])
        }
        for i in top_indices
    ]

def sample_frames(frames, n):
    """Evenly sample n frames from a list of frame paths."""
    if len(frames) <= n:
        return frames
    indices = np.linspace(0, len(frames)-1, n, dtype=int)
    return [frames[i] for i in indices]

# =============================================================================
# 3. LOAD MODEL (8‑BIT BASE + LORA)
# =============================================================================
print("Loading tokenizer and processor...")
tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
processor = VLChatProcessor.from_pretrained(cfg.model_path)

print("Loading base model in 8‑bit...")
bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_enable_fp32_cpu_offload=True,
    bnb_8bit_compute_dtype=torch.float16,
)
base_model = MultiModalityCausalLM.from_pretrained(
    cfg.model_path,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory={0: "5.6GB", "cpu": "16GB"},
    trust_remote_code=True,
    torch_dtype=torch.float16,
)

# Monkey‑patch missing method required for PEFT compatibility
def _prepare_inputs_for_generation(self, *args, **kwargs):
    return self.language_model.prepare_inputs_for_generation(*args, **kwargs)
base_model.prepare_inputs_for_generation = _prepare_inputs_for_generation.__get__(base_model)

print(f"Loading LoRA adapters from {cfg.lora_path}...")
model = PeftModel.from_pretrained(base_model, cfg.lora_path)
model.eval()
print("Model ready.")

# =============================================================================
# 4. INFERENCE FUNCTION
# =============================================================================
def generate_response(prompt, images):
    """Generate a response from the model given a text prompt and list of PIL images."""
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
            max_new_tokens=cfg.max_new_tokens,
            do_sample=False,
            temperature=0.0,
            use_cache=True,
        )
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = answer.replace("Ġ", " ").replace("Ċ", "\n").strip()
    return answer

# =============================================================================
# 5. EVALUATION LOOP
# =============================================================================
print(f"Evaluating on {len(test_items)} test samples...")

results = []
latencies = []
correct_count = 0
confusion = defaultdict(lambda: defaultdict(int))
all_justifications = [item["justification"] for item in all_items]
start_time = time.perf_counter()

for item in tqdm(test_items, desc="Testing"):
    video_id = item["video_id"]
    frames = sample_frames(item["frames"], cfg.num_frames)
    action = item["action"]
    correct_just = item["justification"]

    # Build multiple‑choice options (distractors from full dataset)
    wrong_candidates = [j for j in all_justifications if j != correct_just]
    wrong = np.random.choice(wrong_candidates, size=cfg.num_choices-1, replace=False).tolist()
    options = [correct_just] + wrong
    np.random.shuffle(options)
    correct_letter = chr(65 + options.index(correct_just))

    # Retrieve similar examples from training set only
    retrieved = retrieve_similar_examples(action, video_id, cfg.rag_top_k)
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
            "video_id": video_id,
            "gt": correct_letter,
            "pred": pred,
            "correct": is_correct,
            "latency": latency,
            "raw_output": raw_answer
        })
    except Exception as e:
        print(f"Error on {video_id}: {e}")
        results.append({"video_id": video_id, "error": str(e)})

# =============================================================================
# 6. METRICS AND SAVING
# =============================================================================
valid_results = [r for r in results if "correct" in r]
accuracy = correct_count / len(valid_results) if valid_results else 0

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
    precision[l] = tp / (tp+fp) if (tp+fp) else 0.0
    recall[l] = tp / (tp+fn) if (tp+fn) else 0.0
    f1[l] = 2 * precision[l] * recall[l] / (precision[l]+recall[l]) if (precision[l]+recall[l]) else 0.0
macro_f1 = sum(f1.values()) / len(labels)

total_time = time.perf_counter() - start_time
throughput = len(valid_results) / total_time if total_time else 0.0

# Print results
print("\n" + "="*60)
print("FINAL TEST RESULTS (held‑out split)")
print("="*60)
print(f"Test set size      : {len(valid_results)}")
print(f"Accuracy           : {accuracy*100:.2f}%")
print(f"Latency mean       : {lat_mean:.3f} s")
print(f"P95 latency        : {lat_p95:.3f} s")
print(f"P99 latency        : {lat_p99:.3f} s")
print(f"Macro F1           : {macro_f1:.3f}")
print(f"Throughput         : {throughput:.2f} samples/sec")
print("\nPer‑class metrics:")
for l in labels:
    print(f"  {l}: P={precision[l]:.2f} R={recall[l]:.2f} F1={f1[l]:.2f}")
print("="*60)

# Save predictions and metrics
with open(cfg.output_json, "w") as f:
    json.dump(results, f, indent=2)

with open(cfg.output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "gt", "pred", "correct", "latency"])
    for r in valid_results:
        writer.writerow([r["video_id"], r["gt"], r["pred"], r["correct"], r["latency"]])

metrics_summary = {
    "test_size": len(valid_results),
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "latency_mean": lat_mean,
    "latency_p95": lat_p95,
    "latency_p99": lat_p99,
    "throughput": throughput,
    "per_class": {
        l: {"precision": precision[l], "recall": recall[l], "f1": f1[l]}
        for l in labels
    }
}
with open(cfg.output_metrics, "w") as f:
    json.dump(metrics_summary, f, indent=2)

print(f"\nResults saved to:")
print(f"  - {cfg.output_json}")
print(f"  - {cfg.output_csv}")
print(f"  - {cfg.output_metrics}")