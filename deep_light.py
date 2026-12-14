import json
import torch
import numpy as np
import time
import re
import csv
from collections import defaultdict
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor
from deepseek_vl.utils.io import load_pil_images
from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from tqdm import tqdm

# =====================================================
# CONFIGURATION (must match training)
# =====================================================
MODEL_PATH = "deepseek-ai/deepseek-vl-1.3b-chat"
LORA_PATH = "./deepseek_lora_finetuned_80"      # final adapter (or epoch_3)
NUM_FRAMES = 8
RAG_TOP_K = 3
NUM_CHOICES = 4
DATASET_JSON = "deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json"
SPLIT_FILE = "dataset_split_80.json"            # saved during training
OUTPUT_JSON = "test_results_finetuned_80.json"
OUTPUT_CSV = "test_results_finetuned_80.csv"

# =====================================================
# LOAD TRAIN/TEST SPLIT FROM TRAINING
# =====================================================
print("Loading dataset and split...")
with open(SPLIT_FILE, "r") as f:
    split = json.load(f)
train_ids = set(split["train"])
test_ids = set(split["test"])
print(f"Train videos: {len(train_ids)}, Test videos: {len(test_ids)}")

# Load full dataset
bddx_reader = BDDXFramesReader(DATASET_JSON)
all_items = []
for vid, data in bddx_reader:
    all_items.append({
        "video_id": vid,
        "action": data["action"],
        "justification": data["justification"]
    })

# Build retrieval index ONLY on TRAIN set (no data leakage)
print("Building retrieval index on TRAIN set only...")
train_items = [item for item in all_items if item["video_id"] in train_ids]
retrieval_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
if torch.cuda.is_available():
    retrieval_model = retrieval_model.to("cuda")
retrieval_corpus = [f"Action: {item['action']} Justification: {item['justification']}" for item in train_items]
corpus_embeddings = retrieval_model.encode(
    retrieval_corpus,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)
# Map video_id to index in retrieval corpus
train_id_to_idx = {item["video_id"]: i for i, item in enumerate(train_items)}

def retrieve_similar_examples(action, current_video_id, k=RAG_TOP_K):
    """Retrieve from TRAIN set only, exclude current video if it belongs to train set."""
    query = retrieval_model.encode(action, convert_to_numpy=True, normalize_embeddings=True)
    sim = corpus_embeddings @ query
    # If current video is in train set (should not happen during test), mask it out
    if current_video_id in train_id_to_idx:
        sim[train_id_to_idx[current_video_id]] = -1
    top_indices = sim.argsort()[-k:][::-1]
    return [{"action": train_items[i]["action"],
             "justification": train_items[i]["justification"],
             "score": float(sim[i])} for i in top_indices]

def sample_frames(frames, n):
    if len(frames) <= n:
        return frames
    indices = np.linspace(0, len(frames)-1, n, dtype=int)
    return [frames[i] for i in indices]

# =====================================================
# LOAD MODEL (8‑bit base + LoRA)
# =====================================================
print("Loading tokenizer and processor...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
processor = VLChatProcessor.from_pretrained(MODEL_PATH)

print("Loading base model in 8‑bit...")
bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_enable_fp32_cpu_offload=True,
    bnb_8bit_compute_dtype=torch.float16,
)
base_model = MultiModalityCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory={0: "5.6GB", "cpu": "16GB"},
    trust_remote_code=True,
    torch_dtype=torch.float16,
)

# Monkey‑patch missing method (required for PEFT)
def _prepare_inputs_for_generation(self, *args, **kwargs):
    return self.language_model.prepare_inputs_for_generation(*args, **kwargs)
base_model.prepare_inputs_for_generation = _prepare_inputs_for_generation.__get__(base_model)

print("Loading LoRA adapters...")
model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()
print("Model ready.")

# =====================================================
# INFERENCE FUNCTION (with torch.no_grad)
# =====================================================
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

# =====================================================
# EVALUATION ON HELD‑OUT TEST SET
# =====================================================
test_videos = []
for vid, data in BDDXFramesReader(DATASET_JSON):
    if vid in test_ids:
        test_videos.append((vid, data))
print(f"Evaluating on {len(test_videos)} test samples...")

results = []
latencies = []
correct_count = 0
confusion = defaultdict(lambda: defaultdict(int))
start_time = time.perf_counter()

for idx, (video_id, video_data) in enumerate(tqdm(test_videos, desc="Testing")):
    frames = sample_frames(video_data["frames"], NUM_FRAMES)
    action = video_data["action"]
    correct_just = video_data["justification"]

    # Build multiple‑choice options (random distractors from full dataset)
    all_justs = [item["justification"] for item in all_items]
    wrong = np.random.choice([j for j in all_justs if j != correct_just],
                             size=NUM_CHOICES-1, replace=False).tolist()
    options = [correct_just] + wrong
    np.random.shuffle(options)
    correct_letter = chr(65 + options.index(correct_just))

    # Retrieve similar examples from TRAIN set only
    retrieved = retrieve_similar_examples(action, video_id, RAG_TOP_K)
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
        pred_letter = match.group(1) if match else "UNKNOWN"
        
        # Map predicted letter to actual justification text
        if pred_letter in ["A", "B", "C", "D"]:
            pred_just = options[ord(pred_letter) - 65]
        else:
            pred_just = "UNKNOWN"
        
        is_correct = (pred_letter == correct_letter)
        correct_symbol = "✓" if is_correct else "✗"
        
        if is_correct:
            correct_count += 1
        confusion[correct_letter][pred_letter] += 1

        results.append({
            "video_id": video_id,
            "gt_letter": correct_letter,
            "gt_justification": correct_just,
            "pred_letter": pred_letter,
            "pred_justification": pred_just,
            "correct": is_correct,
            "correct_symbol": correct_symbol,
            "latency": latency,
            "raw_output": raw_answer
        })
    except Exception as e:
        print(f"Error on {video_id}: {e}")
        results.append({"video_id": video_id, "error": str(e)})

# =====================================================
# METRICS
# =====================================================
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

total_time = time.perf_counter() - start_time
throughput = len(valid) / total_time if total_time else 0

print("\n" + "="*60)
print("FINAL TEST RESULTS (held‑out 20% split)")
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

# Save results (JSON)
with open(OUTPUT_JSON, "w") as f:
    json.dump(results, f, indent=2)

# Save results (CSV) – now includes model answer (predicted justification), correct answer, and symbol
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "gt_letter", "gt_justification", "pred_letter", 
                     "pred_justification", "correct", "correct_symbol", "latency"])
    for r in results:
        if "correct" in r:
            writer.writerow([r["video_id"], r["gt_letter"], r["gt_justification"],
                             r["pred_letter"], r["pred_justification"], 
                             r["correct"], r["correct_symbol"], r["latency"]])
        else:
            writer.writerow([r["video_id"], "ERROR", "", "", "", "", "", ""])

print(f"\nResults saved to {OUTPUT_JSON} and {OUTPUT_CSV}")